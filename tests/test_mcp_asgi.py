"""POST /mcp, GET/DELETE, the connect page and the gate, run in-process.

Authorize is mocked. The transport is a fake that dispatches to the real tool
registry, which calls the real MistifyOperationsService against a fake queue.
No socket is opened and no database or cache is touched.
"""

import json
from types import SimpleNamespace

import httpx
import pytest
from prometheus_client import generate_latest

from src.grpc.server import MistifyOperationsService
from src.mcpserver import tools
from src.mcpserver.asgi import create_app
from src.mcpserver.authorizer import ALLOW, DENY, UNDECIDED, Decision

JWT = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ4In0.c2lnbmF0dXJl"
PAT = "pmp_pat_" + "Z" * 43
MALFORMED_PAT = "pmp_pat_" + "Z" * 42
READ_KEY = tools.READ_KEY
RUN_KEY = tools.RUN_KEY


class FakeAuthorizer:
    def __init__(self, outcome=ALLOW, error=None):
        self.outcome = outcome
        self.error = error
        self.calls = []

    async def authorize(self, credential, key):
        self.calls.append((credential, key))
        if self.error is not None:
            raise self.error
        return Decision(self.outcome)


class FakeQueue:
    def __init__(self):
        self.envelopes = []

    async def enqueue(self, envelope):
        self.envelopes.append(envelope)
        return True

    async def size(self):
        return 3


def app_state():
    return SimpleNamespace(
        fasttext_model=object(),
        classifier=None,
        translator=None,
        embedder=None,
        nlp=None,
        media_operation_runner=SimpleNamespace(available=False),
    )


class Harness:
    def __init__(self, outcome=ALLOW, error=None, with_transport=True):
        self.authorizer = FakeAuthorizer(outcome, error)
        self.queue = FakeQueue()
        self.state = app_state()
        self.transport_principals = []
        transport = self._tool_transport() if with_transport else None
        self.app = create_app(authorizer=self.authorizer, transport=transport)

    def _tool_transport(self):
        service = MistifyOperationsService(self.queue, self.state)

        async def transport(message, principal, caller):
            self.transport_principals.append(principal)
            params = message["params"]
            result = await tools.call_tool(
                params["name"],
                params.get("arguments"),
                principal=principal,
                app_state=self.state,
                queue=self.queue,
                service=service,
                caller=caller,
            )
            return {"jsonrpc": "2.0", "id": message.get("id"), "result": result}

        return transport

    def client(self):
        transport = httpx.ASGITransport(app=self.app, client=("198.51.100.7", 5555))
        return httpx.AsyncClient(transport=transport, base_url="http://mistify.test")


def call(name, arguments=None):
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments or {}},
    }


def bearer(token):
    return {"authorization": f"Bearer {token}"}


def sample(name, **labels):
    """Read one series from the real collector's exposition output."""

    for line in generate_latest().decode().splitlines():
        if line.startswith(name + "{") and all(f'{k}="{v}"' in line for k, v in labels.items()):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


# ---- authentication ------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_credential_is_401_with_bearer_challenge_and_never_authorizes():
    harness = Harness()
    before = sample("mistify_mcp_auth_total", outcome="missing", method="none")
    async with harness.client() as client:
        response = await client.post("/mcp", json=call("list_helpers"))
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert harness.authorizer.calls == []
    assert harness.transport_principals == []
    after = sample("mistify_mcp_auth_total", outcome="missing", method="none")
    assert after - before == 1


@pytest.mark.asyncio
async def test_jwt_is_passed_unchanged_and_allow_runs_the_tool():
    harness = Harness(ALLOW)
    async with harness.client() as client:
        response = await client.post("/mcp", json=call("list_helpers"), headers=bearer(JWT))
    assert response.status_code == 200
    assert harness.authorizer.calls == [(JWT, READ_KEY)]
    assert harness.transport_principals == ["jwt"]
    result = response.json()["result"]
    assert result["status"] == "ok"
    assert [helper["name"] for helper in result["helpers"]][:2] == [
        "AnalyzePosts",
        "DetectLanguage",
    ]


@pytest.mark.asyncio
async def test_deny_is_403_naming_the_missing_key():
    harness = Harness(DENY)
    async with harness.client() as client:
        response = await client.post(
            "/mcp", json=call("run_helper", {"helper": "DetectLanguage"}), headers=bearer(JWT)
        )
    assert response.status_code == 403
    assert RUN_KEY in response.json()["detail"]
    assert response.headers["www-authenticate"] == 'Bearer error="insufficient_scope"'
    assert harness.authorizer.calls == [(JWT, RUN_KEY)]
    assert harness.transport_principals == []


@pytest.mark.asyncio
async def test_malformed_pat_is_401_and_never_reaches_authorize():
    harness = Harness(ALLOW)
    async with harness.client() as client:
        response = await client.post("/mcp", json=call("list_helpers"), headers=bearer(MALFORMED_PAT))
    assert response.status_code == 401
    assert harness.authorizer.calls == []


@pytest.mark.asyncio
async def test_valid_pat_is_passed_unchanged_and_flagged_as_pat():
    harness = Harness(ALLOW)
    async with harness.client() as client:
        response = await client.post("/mcp", json=call("get_health"), headers=bearer(PAT))
    assert response.status_code == 200
    assert harness.authorizer.calls == [(PAT, READ_KEY)]
    assert harness.transport_principals == ["pat"]


@pytest.mark.asyncio
async def test_pat_run_helper_with_dry_run_false_is_refused_and_runs_nothing():
    harness = Harness(ALLOW)
    arguments = {"helper": "DetectLanguage", "arguments": {"text": "hola"}, "dry_run": False}
    async with harness.client() as client:
        response = await client.post(
            "/mcp", json=call("run_helper", arguments), headers=bearer(PAT)
        )
    assert response.status_code == 200
    assert response.json()["result"]["status"] == "refused_token"
    assert harness.authorizer.calls == [(PAT, RUN_KEY)]
    assert harness.queue.envelopes == []


@pytest.mark.asyncio
async def test_authorize_unreachable_is_503_with_retry_after_and_grants_nothing():
    harness = Harness(error=ConnectionError("pompeii unreachable"))
    async with harness.client() as client:
        response = await client.post("/mcp", json=call("list_helpers"), headers=bearer(JWT))
    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert harness.transport_principals == []


@pytest.mark.asyncio
async def test_authorize_undecided_is_503_with_retry_after_and_grants_nothing():
    harness = Harness(UNDECIDED)
    async with harness.client() as client:
        response = await client.post("/mcp", json=call("list_helpers"), headers=bearer(JWT))
    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert harness.transport_principals == []


@pytest.mark.asyncio
async def test_no_authorizer_configured_fails_closed_with_503():
    from src.mcpserver.authorizer import build_authorizer

    app = create_app(
        authorizer=build_authorizer(None, connect=None),
        transport=Harness()._tool_transport(),
    )
    transport = httpx.ASGITransport(app=app, client=("198.51.100.7", 5555))
    async with httpx.AsyncClient(transport=transport, base_url="http://mistify.test") as client:
        response = await client.post("/mcp", json=call("list_helpers"), headers=bearer(JWT))
    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"


@pytest.mark.asyncio
async def test_repeated_failed_sign_ins_return_429_and_stop_authorize():
    harness = Harness(DENY)
    async with harness.client() as client:
        for _ in range(10):
            assert (await client.post("/mcp", json=call("get_health"), headers=bearer(JWT))).status_code == 403
        limited = await client.post("/mcp", json=call("get_health"), headers=bearer(JWT))
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1
    assert len(harness.authorizer.calls) == 10


@pytest.mark.asyncio
async def test_malformed_credentials_count_toward_the_limit():
    harness = Harness(ALLOW)
    async with harness.client() as client:
        for _ in range(10):
            await client.post("/mcp", json=call("get_health"), headers=bearer(MALFORMED_PAT))
        limited = await client.post("/mcp", json=call("get_health"), headers=bearer(JWT))
    assert limited.status_code == 429
    assert harness.authorizer.calls == []


@pytest.mark.asyncio
async def test_credential_never_appears_in_responses_or_metrics():
    harness = Harness(DENY)
    async with harness.client() as client:
        pat_response = await client.post("/mcp", json=call("get_health"), headers=bearer(PAT))
        jwt_response = await client.post("/mcp", json=call("get_health"), headers=bearer(JWT))
    text = generate_latest().decode()
    for secret in (PAT, JWT):
        assert secret not in text
        assert secret not in pat_response.text
        assert secret not in jwt_response.text


# ---- transport and request handling ------------------------------------------------


@pytest.mark.asyncio
async def test_unmounted_transport_is_503_after_admission():
    harness = Harness(ALLOW, with_transport=False)
    async with harness.client() as client:
        response = await client.post("/mcp", json=call("list_helpers"), headers=bearer(JWT))
    assert response.status_code == 503
    assert response.json()["detail"] == "MCP transport is not mounted"
    assert response.headers["retry-after"] == "5"


@pytest.mark.asyncio
async def test_invalid_json_after_admission_is_400():
    harness = Harness(ALLOW)
    async with harness.client() as client:
        response = await client.post(
            "/mcp", content=b"not json", headers={**bearer(JWT), "content-type": "application/json"}
        )
    assert response.status_code == 400
    assert response.json()["error"] == "parse_error"


@pytest.mark.asyncio
async def test_transport_returning_nothing_is_202():
    async def silent(message, principal, caller):
        return None

    app = create_app(authorizer=FakeAuthorizer(ALLOW), transport=silent)
    transport = httpx.ASGITransport(app=app, client=("198.51.100.7", 5555))
    async with httpx.AsyncClient(transport=transport, base_url="http://mistify.test") as client:
        response = await client.post("/mcp", json=call("list_helpers"), headers=bearer(JWT))
    assert response.status_code == 202
    assert response.content == b""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, expected_key",
    [
        (call("run_helper"), RUN_KEY),
        (call("list_helpers"), READ_KEY),
        (call("unknown_tool"), READ_KEY),
        ({"method": "tools/call", "params": "text"}, READ_KEY),
        ({"method": "tools/call", "params": {"name": 5}}, READ_KEY),
        ({"method": "tools/list"}, READ_KEY),
        ([1, 2, 3], READ_KEY),
    ],
)
async def test_permission_key_follows_the_tool_called(body, expected_key):
    async def echo(message, principal, caller):
        return {"jsonrpc": "2.0", "result": {"status": "ok"}}

    authorizer = FakeAuthorizer(ALLOW)
    app = create_app(authorizer=authorizer, transport=echo)
    transport = httpx.ASGITransport(app=app, client=("198.51.100.7", 5555))
    async with httpx.AsyncClient(transport=transport, base_url="http://mistify.test") as client:
        await client.post("/mcp", json=body, headers=bearer(JWT))
    assert authorizer.calls == [(JWT, expected_key)]


@pytest.mark.asyncio
async def test_non_json_body_uses_the_read_key():
    async def echo(message, principal, caller):
        return {"jsonrpc": "2.0"}

    authorizer = FakeAuthorizer(ALLOW)
    app = create_app(authorizer=authorizer, transport=echo)
    transport = httpx.ASGITransport(app=app, client=("198.51.100.7", 5555))
    async with httpx.AsyncClient(transport=transport, base_url="http://mistify.test") as client:
        response = await client.post("/mcp", content=b"{bad", headers=bearer(JWT))
    assert authorizer.calls == [(JWT, READ_KEY)]
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_oversized_body_is_413():
    harness = Harness(ALLOW)
    async with harness.client() as client:
        response = await client.post("/mcp", content=b"x" * ((1 << 20) + 1))
    assert response.status_code == 413


async def _raw(app, body_chunks, headers=(), client=("198.51.100.7", 5555), method="POST", path="/mcp", query=b""):
    """Drive the ASGI app directly so the body can arrive in several chunks."""

    sent = []
    chunks = list(body_chunks)

    async def receive():
        chunk, more = chunks.pop(0)
        return {"type": "http.request", "body": chunk, "more_body": more}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "query_string": query,
        "headers": [(name.encode(), value.encode()) for name, value in headers],
        "client": client,
    }
    await app(scope, receive, send)
    status = sent[0]["status"]
    body = sent[1]["body"]
    return status, body, dict((k.decode(), v.decode()) for k, v in sent[0]["headers"])


@pytest.mark.asyncio
async def test_body_arriving_in_chunks_is_joined_before_routing():
    seen = []

    async def record(message, principal, caller):
        seen.append(message)
        return {"jsonrpc": "2.0"}

    app = create_app(authorizer=FakeAuthorizer(ALLOW), transport=record)
    raw = json.dumps({"method": "tools/list"}).encode()
    status, _, _ = await _raw(
        app, [(raw[:5], True), (raw[5:], False)], headers=[("authorization", f"Bearer {JWT}")]
    )
    assert status == 200
    assert seen == [{"method": "tools/list"}]


@pytest.mark.asyncio
async def test_chunked_body_over_the_limit_is_413():
    app = create_app(authorizer=FakeAuthorizer(ALLOW))
    half = b"x" * ((1 << 19) + 1)
    status, _, _ = await _raw(app, [(half, True), (half, True), (half, False)])
    assert status == 413


@pytest.mark.asyncio
async def test_non_http_scopes_are_ignored():
    app = create_app(authorizer=FakeAuthorizer(ALLOW))
    sent = []

    async def receive():
        return {}

    async def send(message):
        sent.append(message)

    await app({"type": "lifespan"}, receive, send)
    assert sent == []


@pytest.mark.asyncio
async def test_scope_without_client_is_admitted_under_unknown_client():
    app = create_app(authorizer=FakeAuthorizer(ALLOW), transport=lambda m, p, c: _ok())
    status, _, _ = await _raw(
        app, [(b"{}", False)], headers=[("authorization", f"Bearer {JWT}")], client=None
    )
    assert status == 200


async def _ok():
    return {"jsonrpc": "2.0"}


# ---- routes, methods and the connect page -------------------------------------------


@pytest.mark.asyncio
async def test_get_and_delete_on_mcp_are_405():
    harness = Harness()
    async with harness.client() as client:
        get = await client.get("/mcp", headers={"accept": "application/json"})
        delete = await client.delete("/mcp")
    for response in (get, delete):
        assert response.status_code == 405
        assert response.headers["allow"] == "POST"


@pytest.mark.asyncio
async def test_browser_get_receives_a_no_store_connect_page():
    harness = Harness()
    async with harness.client() as client:
        response = await client.get("/mcp", headers={"accept": "text/html,application/xhtml+xml"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-store"
    assert '<main data-kind="connect">' in response.text
    assert "This address is the MCP endpoint for Mistify." in response.text
    assert "Add <code>/mcp</code> as a custom connector" in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "accept, status",
    [
        ("text/html", 200),
        ("text/html, application/json;q=0.5", 200),
        ("text/html;level=1", 200),
        ("text/html;q=0.5, application/json", 405),
        ("text/html;q=bogus", 405),
        ("application/json", 405),
        ("text/event-stream", 405),
        ("text/plain", 405),
        ("*/*", 405),
    ],
)
async def test_accept_header_decides_the_browser_page(accept, status):
    harness = Harness()
    async with harness.client() as client:
        response = await client.get("/mcp", headers={"accept": accept})
    assert response.status_code == status


@pytest.mark.asyncio
async def test_unknown_path_is_404():
    harness = Harness()
    async with harness.client() as client:
        response = await client.get("/nope")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_wrong_method_on_an_oauth_route_is_405_with_allow():
    harness = Harness()
    async with harness.client() as client:
        response = await client.get("/oauth/token")
    assert response.status_code == 405
    assert response.headers["allow"] == "POST"


@pytest.mark.asyncio
async def test_oversized_oauth_form_is_413():
    from src.mcpserver.oauth import OAuthSettings

    async def exchange(code, redirect_uri):
        return "t"

    settings = OAuthSettings(
        hmac_key=b"fictional-hmac-key-for-unit-tests",
        public_base_url="https://api.mistify.test",
        cognito_authorize_url="https://cognito.test/authorize",
        client_id="client",
        exchange=exchange,
    )
    app = create_app(authorizer=FakeAuthorizer(ALLOW), oauth=settings)
    transport = httpx.ASGITransport(app=app, client=("198.51.100.7", 5555))
    async with httpx.AsyncClient(transport=transport, base_url="http://mistify.test") as client:
        response = await client.post("/oauth/token", content=b"x" * ((1 << 20) + 1))
    assert response.status_code == 413


@pytest.mark.asyncio
async def test_oauth_routes_answer_503_without_an_hmac_key():
    from src.mcpserver.oauth import OAuthSettings

    async def exchange(code, redirect_uri):
        return "t"

    settings = OAuthSettings(
        hmac_key=None,
        public_base_url="https://api.mistify.test",
        cognito_authorize_url="https://cognito.test/authorize",
        client_id="client",
        exchange=exchange,
    )
    app = create_app(authorizer=FakeAuthorizer(ALLOW), oauth=settings)
    transport = httpx.ASGITransport(app=app, client=("198.51.100.7", 5555))
    async with httpx.AsyncClient(transport=transport, base_url="http://mistify.test") as client:
        response = await client.get("/.well-known/oauth-authorization-server")
    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert sample("mistify_mcp_oauth_total", step="discovery", outcome="unconfigured") >= 1


# ---- batches, nesting and caller identity ----------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        json.dumps([call("list_helpers"), call("run_helper")]).encode(),
        json.dumps([call("run_helper")]).encode(),
        b'"tools/call"',
    ],
)
async def test_batches_and_non_objects_are_400_and_never_reach_the_transport(body):
    harness = Harness(ALLOW)
    async with harness.client() as client:
        response = await client.post("/mcp", content=body, headers=bearer(JWT))
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"
    assert harness.transport_principals == []
    assert harness.queue.envelopes == []


@pytest.mark.asyncio
async def test_deeply_nested_body_is_400():
    harness = Harness(ALLOW)
    async with harness.client() as client:
        response = await client.post("/mcp", content=b"[" * 100_000, headers=bearer(JWT))
    assert response.status_code == 400
    assert response.json()["error"] == "parse_error"


@pytest.mark.asyncio
async def test_caller_from_authorize_reaches_the_transport():
    class Named:
        async def authorize(self, credential, key):
            return Decision(ALLOW, caller="user-1")

    seen = []

    async def record(message, principal, caller):
        seen.append((principal, caller))
        return {"jsonrpc": "2.0"}

    app = create_app(authorizer=Named(), transport=record)
    await _raw(app, [(b"{}", False)], headers=[("authorization", f"Bearer {JWT}")])
    assert seen == [("jwt", "user-1")]


@pytest.mark.asyncio
async def test_the_authorize_port_body_is_a_no_op_stub():
    from src.mcpserver.authorizer import Authorizer

    assert await Authorizer.authorize(None, "credential", "key") is None

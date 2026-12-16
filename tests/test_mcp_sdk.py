"""The official `mcp` SDK transport (src/mcpserver/sdk.py), in-process.

Every dependency is a fake: Authorize, the operation queue and the helper service.
Requests go through the ASGI app with httpx's in-process transport, so no socket
is opened. The real socket check lives in tests/integration/mcp_endpoint.int.spec.py.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from src.grpc.mistify import operations_pb2
from src.mcpserver import sdk
from src.mcpserver.asgi import create_app
from src.mcpserver.authorizer import ALLOW, DENY, UNDECIDED, Decision

JWT = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ1In0.c2ln"
PAT = "pmp_pat_" + "A" * 43
READ_KEY = "mistify:helpers:read"
RUN_KEY = "mistify:helpers:run"


class FakeAuthorizer:
    def __init__(self, outcome=ALLOW, caller="operator-1"):
        self.outcome = outcome
        self.caller = caller
        self.calls = []

    async def authorize(self, credential, key):
        self.calls.append((credential, key))
        return Decision(self.outcome, caller=self.caller)


class FakeQueue:
    def __init__(self, size=3, error=None):
        self._size = size
        self._error = error

    async def size(self):
        if self._error is not None:
            raise self._error
        return self._size


def _app_state():
    return SimpleNamespace(
        config={"LANGUAGE_DETECTOR": "lid176"},
        fasttext_model=object(),
        classifier=None,
        translator=None,
        embedder=None,
        nlp=None,
        translator_model_name="none",
        media_operation_runner=SimpleNamespace(available=False),
    )


def _service():
    service = SimpleNamespace()
    service.EmbedText = AsyncMock(return_value=operations_pb2.EnqueueAnalysisResponse())
    return service


def _transport(queue=None, service=None):
    return sdk.build_transport(
        app_state=_app_state(),
        queue=queue or FakeQueue(),
        service=service or _service(),
        version="1.3.0",
    )


def _call(name, arguments=None):
    return {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments or {}},
    }


def _http(authorizer, transport):
    app = create_app(authorizer=authorizer, transport=transport)
    client_transport = httpx.ASGITransport(app=app, client=("198.51.100.7", 5555))
    return httpx.AsyncClient(transport=client_transport, base_url="http://mistify.test")


def _structured(reply):
    return reply["result"]["structuredContent"]


# ---- JSON-RPC handling --------------------------------------------------------------


@pytest.mark.asyncio
async def test_initialize_answers_with_server_identity_and_tool_capability():
    reply = await _transport()(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                    "clientInfo": {"name": "client", "version": "0"}}},
        "jwt",
        "operator-1",
    )

    assert reply["id"] == 1
    assert reply["result"]["protocolVersion"] == sdk.types.LATEST_PROTOCOL_VERSION
    assert reply["result"]["serverInfo"] == {"name": "mistify", "version": "1.3.0"}
    assert "tools" in reply["result"]["capabilities"]
    assert "untrusted" in reply["result"]["instructions"]


@pytest.mark.asyncio
async def test_notification_has_no_reply():
    reply = await _transport()(
        {"jsonrpc": "2.0", "method": "notifications/initialized"}, "jwt", "c"
    )

    assert reply is None


@pytest.mark.asyncio
async def test_tools_list_names_both_read_tools_and_the_write_tool_with_keys():
    reply = await _transport()({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, "jwt", "c")

    tools = {tool["name"]: tool for tool in reply["result"]["tools"]}
    assert set(tools) == {"list_helpers", "get_health", "run_helper"}
    assert READ_KEY in tools["list_helpers"]["description"]
    assert READ_KEY in tools["get_health"]["description"]
    assert RUN_KEY in tools["run_helper"]["description"]
    assert tools["list_helpers"]["annotations"] == {"readOnlyHint": True}
    assert tools["run_helper"]["annotations"] == {"readOnlyHint": False}
    assert tools["run_helper"]["inputSchema"]["required"] == ["helper"]


@pytest.mark.asyncio
async def test_list_helpers_through_the_sdk_reports_in_process_state():
    reply = await _transport()(_call("list_helpers"), "jwt", "c")

    payload = _structured(reply)
    assert payload["status"] == "ok"
    names = [helper["name"] for helper in payload["helpers"]]
    assert "AnalyzePosts" in names and len(names) == 8
    analyze = next(h for h in payload["helpers"] if h["name"] == "AnalyzePosts")
    assert analyze["model"] is None


@pytest.mark.asyncio
async def test_get_health_reports_the_queue_size_through_the_sdk():
    reply = await _transport(queue=FakeQueue(size=5))(_call("get_health"), "jwt", "c")

    payload = _structured(reply)
    assert payload["queue_size"] == 5
    assert payload["upstream"] == {"name": "operation_queue", "healthy": True}


@pytest.mark.asyncio
async def test_run_helper_dry_run_is_the_default_and_returns_a_confirm_text():
    reply = await _transport()(
        _call("run_helper", {"helper": "EmbedText", "arguments": {"content": "hi"}}), "jwt", "c"
    )

    payload = _structured(reply)
    assert payload["status"] == "dry_run"
    assert payload["cost_class"] == "model"
    assert payload["confirm"].startswith("confirm-run-helper:")


@pytest.mark.asyncio
async def test_run_helper_exact_confirm_runs_the_service_handler_once():
    fake = _service()
    transport = _transport(service=fake)
    arguments = {"helper": "EmbedText", "arguments": {"content": "hi"}}
    dry = _structured(await transport(_call("run_helper", arguments), "jwt", "c"))

    done = await transport(
        _call("run_helper", {**arguments, "dry_run": False, "confirm": dry["confirm"]}), "jwt", "c"
    )

    assert _structured(done)["status"] == "ok"
    fake.EmbedText.assert_awaited_once()


@pytest.mark.asyncio
async def test_run_helper_wrong_confirm_is_refused_and_runs_nothing():
    fake = _service()
    reply = await _transport(service=fake)(
        _call("run_helper", {"helper": "EmbedText", "dry_run": False, "confirm": "nope"}),
        "jwt",
        "c",
    )

    assert _structured(reply)["status"] == "refused_confirmation"
    fake.EmbedText.assert_not_awaited()


@pytest.mark.asyncio
async def test_unknown_method_is_method_not_found():
    reply = await _transport()({"jsonrpc": "2.0", "id": 3, "method": "nope/nope"}, "jwt", "c")

    assert reply["error"]["code"] == sdk.METHOD_NOT_FOUND
    assert reply["id"] == 3


@pytest.mark.asyncio
async def test_known_method_without_a_handler_is_method_not_found():
    reply = await _transport()({"jsonrpc": "2.0", "id": 4, "method": "resources/list"}, "jwt", "c")

    assert reply["error"]["code"] == sdk.METHOD_NOT_FOUND


@pytest.mark.asyncio
async def test_bad_parameters_are_an_invalid_request():
    reply = await _transport()(
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": 12}}, "jwt", "c"
    )

    assert reply["error"]["code"] == sdk.INVALID_REQUEST


@pytest.mark.asyncio
async def test_ping_is_answered_with_an_empty_result():
    reply = await _transport()({"jsonrpc": "2.0", "id": 6, "method": "ping"}, "jwt", "c")

    assert reply == {"jsonrpc": "2.0", "id": 6, "result": {}}


@pytest.mark.asyncio
async def test_a_failing_handler_is_a_generic_internal_error_without_its_detail():
    server = sdk.build_server(
        app_state=_app_state(), queue=FakeQueue(), service=_service(), version="1.3.0"
    )

    async def broken(_request):
        raise RuntimeError("secret-detail-from-inside")

    server.request_handlers[sdk.types.PingRequest] = broken
    reply = await sdk._handle(server, {"jsonrpc": "2.0", "id": 8, "method": "ping"}, "pat", "c")

    assert reply == {
        "jsonrpc": "2.0",
        "id": 8,
        "error": {"code": sdk.INTERNAL_ERROR, "message": "internal error"},
    }
    assert "secret-detail" not in json.dumps(reply)


@pytest.mark.asyncio
async def test_a_service_error_inside_a_write_is_an_error_result_and_no_reply_detail_is_added():
    fake = _service()
    fake.EmbedText = AsyncMock(side_effect=RuntimeError("upstream exploded"))
    transport = _transport(service=fake)
    arguments = {"helper": "EmbedText", "arguments": {"content": "hi"}}
    dry = _structured(await transport(_call("run_helper", arguments), "jwt", "c"))

    reply = await transport(
        _call("run_helper", {**arguments, "dry_run": False, "confirm": dry["confirm"]}), "jwt", "c"
    )

    assert reply["result"]["isError"] is True
    fake.EmbedText.assert_awaited_once()


@pytest.mark.asyncio
async def test_admitted_identity_is_not_left_in_the_context_after_a_call():
    await _transport()(_call("list_helpers"), "pat", "operator-9")

    assert sdk._ADMITTED.get() == ("", "")


# ---- through the gate, at the ASGI level -----------------------------------------------


@pytest.mark.asyncio
async def test_jwt_initialize_is_served_after_admission():
    authorizer = FakeAuthorizer(ALLOW)
    async with _http(authorizer, _transport()) as client:
        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                  "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                             "clientInfo": {"name": "c", "version": "0"}}},
            headers={"Authorization": f"Bearer {JWT}"},
        )

    assert response.status_code == 200
    assert response.json()["result"]["serverInfo"]["name"] == "mistify"
    assert authorizer.calls == [(JWT, READ_KEY)]


@pytest.mark.asyncio
async def test_pat_dry_run_is_allowed_and_pat_write_is_refused_token_without_running():
    authorizer = FakeAuthorizer(ALLOW)
    fake = _service()
    async with _http(authorizer, _transport(service=fake)) as client:
        dry = await client.post(
            "/mcp",
            json=_call("run_helper", {"helper": "EmbedText", "arguments": {"content": "x"}}),
            headers={"Authorization": f"Bearer {PAT}"},
        )
        write = await client.post(
            "/mcp",
            json=_call("run_helper", {"helper": "EmbedText", "dry_run": False,
                                      "arguments": {"content": "x"}, "confirm": "x"}),
            headers={"Authorization": f"Bearer {PAT}"},
        )

    assert _structured(dry.json())["status"] == "dry_run"
    assert _structured(write.json())["status"] == "refused_token"
    fake.EmbedText.assert_not_awaited()
    assert (PAT, RUN_KEY) in authorizer.calls


@pytest.mark.asyncio
async def test_a_denied_write_is_403_and_names_the_missing_key():
    async with _http(FakeAuthorizer(DENY), _transport()) as client:
        response = await client.post(
            "/mcp",
            json=_call("run_helper", {"helper": "EmbedText"}),
            headers={"Authorization": f"Bearer {JWT}"},
        )

    assert response.status_code == 403
    assert RUN_KEY in response.json()["detail"]


@pytest.mark.asyncio
async def test_an_undecided_authorize_is_503_with_retry_after():
    async with _http(FakeAuthorizer(UNDECIDED), _transport()) as client:
        response = await client.post(
            "/mcp", json=_call("list_helpers"), headers={"Authorization": f"Bearer {JWT}"}
        )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"


@pytest.mark.asyncio
async def test_a_batch_is_refused_after_admission():
    async with _http(FakeAuthorizer(ALLOW), _transport()) as client:
        response = await client.post(
            "/mcp", json=[_call("list_helpers")], headers={"Authorization": f"Bearer {JWT}"}
        )

    assert response.status_code == 400


# ---- regression: issue #66 contract key and the SDK floor ----------------------------


def test_run_helper_is_gated_on_the_contract_key_mistify_helpers_run():
    # Issue #66: "Permission keys mistify:helpers:read, mistify:helpers:run".
    from src.mcpserver import tools

    assert tools.RUN_KEY == "mistify:helpers:run"
    assert {tool.key for tool in tools.TOOLS.values()} == {
        "mistify:helpers:read",
        "mistify:helpers:run",
    }
    assert tools.key_for_tool_call("run_helper") == "mistify:helpers:run"


def _toml_reader():
    # CI runs Python 3.10, which has no stdlib tomllib; pytest depends on tomli there.
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    return tomllib


def test_toml_reader_falls_back_to_tomli_without_stdlib_tomllib(monkeypatch):
    # Regression for CI run 49789931738: ModuleNotFoundError: No module named 'tomllib'.
    import sys
    import types

    fake_tomli = types.ModuleType("tomli")
    monkeypatch.setitem(sys.modules, "tomllib", None)
    monkeypatch.setitem(sys.modules, "tomli", fake_tomli)
    assert _toml_reader() is fake_tomli


def test_declared_mcp_range_starts_at_structured_tool_output():
    # sdk.py returns a dict from @server.call_tool() (structured output), which mcp
    # only supports from 1.10; 1.9.x turns the dict into a list of keys and fails.
    import pathlib

    from packaging.requirements import Requirement

    tomllib = _toml_reader()

    root = pathlib.Path(__file__).resolve().parents[1]
    manifest = tomllib.loads((root / "pyproject.toml").read_text())
    (spec,) = [
        Requirement(dep).specifier
        for dep in manifest["project"]["dependencies"]
        if Requirement(dep).name == "mcp"
    ]
    assert "1.9.4" not in spec
    assert "1.9.99" not in spec
    assert "1.10.0" in spec
    assert "1.10.1" in spec

    lock = tomllib.loads((root / "uv.lock").read_text())
    (project,) = [pkg for pkg in lock["package"] if pkg["name"] == "mistify"]
    (locked,) = [dep for dep in project["metadata"]["requires-dist"] if dep["name"] == "mcp"]
    assert set(locked["specifier"].split(",")) == {str(s) for s in spec}

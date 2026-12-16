"""Promotion check: the MCP app on a real loopback socket.

Integration name (*.int.spec.py): no workflow invokes it. It starts uvicorn on
127.0.0.1 in this process with an injected Authorize fake and an in-memory
operation queue, then makes HTTP calls to it. No Redis, model or Pompeii is used.
Run by hand: uv run pytest tests/integration/mcp_endpoint.int.spec.py -q
"""

import asyncio
import socket
from types import SimpleNamespace

import httpx
import pytest
import uvicorn

from src.mcpserver.asgi import create_app
from src.mcpserver.authorizer import ALLOW, Decision
from src.mcpserver.sdk import build_transport

JWT = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ1In0.c2ln"


class AllowAll:
    async def authorize(self, credential, key):
        return Decision(ALLOW, caller="operator-1")


class Queue:
    async def size(self):
        return 0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.asyncio
async def test_initialize_and_a_missing_credential_over_a_real_socket():
    app_state = SimpleNamespace(
        config={"LANGUAGE_DETECTOR": "lid176"},
        fasttext_model=None,
        classifier=None,
        translator=None,
        embedder=None,
        nlp=None,
        translator_model_name="none",
        media_operation_runner=SimpleNamespace(available=False),
    )
    app = create_app(
        authorizer=AllowAll(),
        transport=build_transport(
            app_state=app_state, queue=Queue(), service=None, version="1.3.0"
        ),
    )
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off")
    )
    task = asyncio.create_task(server.serve())
    try:
        for _ in range(250):
            if server.started:
                break
            await asyncio.sleep(0.02)
        assert server.started
        base = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(timeout=10) as client:
            anonymous = await client.post(f"{base}/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
            initialized = await client.post(
                f"{base}/mcp",
                json={"jsonrpc": "2.0", "id": 2, "method": "initialize",
                      "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "promotion", "version": "0"}}},
                headers={"Authorization": f"Bearer {JWT}"},
            )
    finally:
        server.should_exit = True
        await task

    assert anonymous.status_code == 401
    assert anonymous.headers["www-authenticate"] == "Bearer"
    assert initialized.status_code == 200
    assert initialized.json()["result"]["serverInfo"]["name"] == "mistify"

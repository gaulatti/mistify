"""Promotion check: POST /mcp over a real loopback socket (not run by any workflow).

uvicorn serves the MCP app on 127.0.0.1 with the SDK transport and a fake
Authorize; the client is httpx over TCP. Nothing else is contacted: no database,
cache or Pompeii service. Run explicitly:

    uv run pytest tests/integration/mcp_endpoint.int.spec.py -q
"""

import asyncio
import socket
from types import SimpleNamespace

import httpx
import pytest
import uvicorn

from src.grpc.mistify import operations_pb2
from src.mcpserver.asgi import create_app
from src.mcpserver.authorizer import ALLOW, Decision
from src.mcpserver.sdk import Deps, SdkTransport

pytestmark = pytest.mark.asyncio

JWT = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ4In0.c2lnbmF0dXJl"


class FakeAuthorizer:
    async def authorize(self, credential, key):
        return Decision(ALLOW, caller="socket-caller")


class FakeQueue:
    async def size(self):
        return 0


class FakeService:
    async def DetectLanguage(self, request, context):
        return operations_pb2.EnqueueAnalysisResponse()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


async def test_initialize_and_tools_list_over_a_socket():
    transport = SdkTransport(
        Deps(
            app_state=SimpleNamespace(
                config={"LANGUAGE_DETECTOR": "lid176"},
                fasttext_model=None,
                classifier=None,
                translator=None,
                embedder=None,
                nlp=None,
                translator_model_name="none",
                media_operation_runner=SimpleNamespace(available=False),
            ),
            queue=FakeQueue(),
            service=FakeService(),
        )
    )
    app = create_app(authorizer=FakeAuthorizer(), transport=transport)
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", log_level="warning")
    )
    async with transport.lifespan():
        serving = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            headers = {"authorization": f"Bearer {JWT}"}
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                init = await client.post(
                    "/mcp",
                    headers=headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-06-18",
                            "capabilities": {},
                            "clientInfo": {"name": "promotion", "version": "1"},
                        },
                    },
                )
                listed = await client.post(
                    "/mcp",
                    headers=headers,
                    json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                )
                unauthenticated = await client.post(
                    "/mcp", json={"jsonrpc": "2.0", "id": 3, "method": "tools/list"}
                )
        finally:
            server.should_exit = True
            await serving

    assert init.status_code == 200
    assert init.json()["result"]["serverInfo"]["name"] == "mistify"
    names = [tool["name"] for tool in listed.json()["result"]["tools"]]
    assert names == ["list_helpers", "get_health", "run_helper"]
    assert unauthenticated.status_code == 401
    assert unauthenticated.headers["www-authenticate"] == "Bearer"

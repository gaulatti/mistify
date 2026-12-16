"""The MCP mount in `src/server.py`: the process app routes /mcp and the OAuth paths.

Runs the real module-level `app` in-process through httpx's ASGI transport. Nothing
is listened on and no model loads. With no Authorize connector and no OAuth
settings, every credential is refused 503 and the sign-in proxy answers 503.
"""

import os

import httpx
import pytest

os.environ.setdefault("LOAD_MODELS_ON_STARTUP", "false")

from src import server  # noqa: E402
from src.mcpserver import asgi as mcp_asgi  # noqa: E402

JWT = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ1In0.c2ln"


def _client():
    transport = httpx.ASGITransport(app=server.app, client=("198.51.100.7", 5555))
    return httpx.AsyncClient(transport=transport, base_url="http://mistify.test")


def test_every_mcp_path_is_routed_by_the_process_app():
    registered = {route.path for route in server.app.routes}

    assert set(mcp_asgi.route_paths()) <= registered
    assert "/mcp" in registered
    assert "/.well-known/oauth-authorization-server" in registered


@pytest.mark.asyncio
async def test_no_credential_is_401_with_a_bearer_challenge():
    async with _client() as client:
        response = await client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}
        )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.asyncio
async def test_a_jwt_is_503_with_retry_after_while_no_authorize_connector_is_injected():
    async with _client() as client:
        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"Authorization": f"Bearer {JWT}"},
        )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"


@pytest.mark.asyncio
async def test_the_oauth_proxy_is_503_when_no_settings_are_injected():
    async with _client() as client:
        response = await client.get("/.well-known/oauth-authorization-server")

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"


@pytest.mark.asyncio
async def test_the_existing_health_route_still_answers():
    async with _client() as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

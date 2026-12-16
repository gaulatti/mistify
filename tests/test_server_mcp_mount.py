"""The MCP routes on the service's FastAPI app (`src/server.py`), run in-process.

The gate answers before the SDK transport is reached, and Authorize has no
connector in this repository, so these requests never leave the process. No
socket is opened and no database or cache is touched.
"""

import os

os.environ["LOAD_MODELS_ON_STARTUP"] = "false"
os.environ["METRICS_BEARER_TOKEN"] = "server-test-scrape-token"

import httpx  # noqa: E402
import pytest  # noqa: E402

from src import server  # noqa: E402
from src.mcpserver.asgi import DISCOVERY_PATH, MCP_PATH, OAUTH_ROUTES  # noqa: E402

pytestmark = pytest.mark.asyncio

JWT = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ4In0.c2lnbmF0dXJl"


def _client():
    transport = httpx.ASGITransport(app=server.app, client=("198.51.100.9", 4444))
    return httpx.AsyncClient(transport=transport, base_url="http://mistify.test")


async def test_the_mcp_and_sign_in_paths_are_routes_on_the_service_app():
    paths = {getattr(route, "path", None) for route in server.app.routes}

    assert MCP_PATH in paths
    assert DISCOVERY_PATH in paths
    assert set(OAUTH_ROUTES) <= paths


async def test_a_post_without_a_credential_is_401_with_a_bearer_challenge():
    async with _client() as client:
        response = await client.post(MCP_PATH, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


async def test_a_credential_with_no_authorizer_is_503_with_retry_after_five():
    async with _client() as client:
        response = await client.post(
            MCP_PATH,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            headers={"authorization": f"Bearer {JWT}"},
        )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert response.json()["error"] == "temporarily_unavailable"


async def test_the_sign_in_discovery_document_is_503_until_the_owner_configures_it():
    async with _client() as client:
        response = await client.get(DISCOVERY_PATH)

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"


async def test_an_oauth_route_is_served_by_the_mcp_app_not_the_fastapi_404():
    async with _client() as client:
        response = await client.post("/oauth/token", data={"grant_type": "authorization_code"})

    assert response.status_code == 503
    assert response.json() == {"error": "temporarily_unavailable"}


async def test_a_wrong_method_on_an_oauth_route_is_405_with_allow():
    async with _client() as client:
        response = await client.get("/oauth/token")

    assert response.status_code == 405
    assert response.headers["allow"] == "POST"


async def test_the_existing_health_route_is_still_served_by_fastapi():
    async with _client() as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

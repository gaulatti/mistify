"""Promotion check for #66: the MCP ASGI app answers end to end and fails closed.

Integration-named on purpose: CI never collects it (docs/ci-cd-standard.md). It
builds the app the way a deployment would, with the Authorize target chosen from
MISTIFY_ENVIRONMENT and no connector, and runs in-process through httpx's ASGI
transport: no socket, no Redis and no model.
"""

import os

import httpx
import pytest

from src.mcpserver.asgi import create_app
from src.mcpserver.authorizer import build_authorizer
from src.mcpserver.oauth import OAuthSettings

JWT = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ4In0.c2lnbmF0dXJl"


async def _no_exchange(code, redirect_uri):
    raise RuntimeError("Cognito is not reachable from the promotion check")


@pytest.mark.asyncio
async def test_discovery_the_bearer_challenge_and_fail_closed_authorize(monkeypatch):
    monkeypatch.delenv("MISTIFY_ENVIRONMENT", raising=False)
    settings = OAuthSettings(
        hmac_key=b"promotion-check-key",
        public_base_url="https://api.mistify.test",
        cognito_authorize_url="https://cognito.test/oauth2/authorize",
        client_id="promotion-check",
        exchange=_no_exchange,
    )
    app = create_app(
        authorizer=build_authorizer(os.environ.get("MISTIFY_ENVIRONMENT"), None),
        oauth=settings,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="https://api.mistify.test") as client:
        discovery = await client.get("/.well-known/oauth-authorization-server")
        challenge = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        closed = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"authorization": f"Bearer {JWT}"},
        )

    assert discovery.status_code == 200
    assert discovery.json()["code_challenge_methods_supported"] == ["S256"]
    assert challenge.status_code == 401
    assert challenge.headers["www-authenticate"].startswith("Bearer")
    assert closed.status_code == 503
    assert closed.headers["retry-after"] == "5"

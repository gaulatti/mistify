"""Cognito authorization-code exchange for the OAuth callback (SDK-free).

make_exchange builds the ExchangeCode that OAuthSettings.exchange expects. The
exchange posts the code, redirect_uri and the client identity to the token
endpoint through an injected HTTP client, and returns the access token.

Failure rule: a transport error, a status other than 200, or a response without
a string access_token raises. The callback turns any raise into 503 and has
already consumed the pending sign-in, so it is never reused.

The HTTP client, token endpoint, client id and client secret are injected. This
module reads no environment and opens no connection of its own.
"""

from __future__ import annotations

import base64
from typing import Any

from src.mcpserver.oauth import ExchangeCode


class ExchangeError(Exception):
    """The token endpoint did not return an access token."""


# An async HTTP client; only post(url, data=..., headers=...) is used (httpx.AsyncClient fits).
HttpClient = Any


def make_exchange(
    *,
    http: HttpClient,
    token_endpoint: str,
    client_id: str,
    client_secret: str | None = None,
) -> ExchangeCode:
    """Return an ExchangeCode bound to one token endpoint and one client identity.

    The token endpoint must be https: the code and any client secret travel to it.
    """

    if not token_endpoint.startswith("https://"):
        raise ValueError("the token endpoint must be an https URL")
    if not client_id:
        raise ValueError("a client id is required")

    headers = {"accept": "application/json"}
    if client_secret:
        # Cognito's confidential-client form: HTTP Basic with the client id and secret.
        credential = base64.b64encode(f"{client_id}:{client_secret}".encode()).decode()
        headers["authorization"] = f"Basic {credential}"

    async def exchange(code: str, redirect_uri: str) -> str:
        form = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "client_id": client_id,
        }
        response = await http.post(token_endpoint, data=form, headers=headers)
        if response.status_code != 200:
            raise ExchangeError(f"token endpoint answered {response.status_code}")
        try:
            body = response.json()
        except ValueError as error:
            raise ExchangeError("token response is not JSON") from error
        token = body.get("access_token") if isinstance(body, dict) else None
        if not isinstance(token, str) or not token:
            raise ExchangeError("token response has no access_token")
        return token

    return exchange

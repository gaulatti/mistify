"""Cognito token exchange: unit tests with a fake HTTP client.

No test here opens a socket or reaches Cognito, and none touches a database.
The HTTP client is a fake that records each post and returns a canned response.
"""

import base64
import hashlib
import json
import re
from urllib.parse import parse_qs, urlsplit

import pytest

from src.mcpserver.cognito import ExchangeError, make_exchange
from src.mcpserver.oauth import OAuthProxy, OAuthSettings, callback_cookie_name

TOKEN_ENDPOINT = "https://auth.cognito.test/oauth2/token"
CLIENT_ID = "client-test-id"
OWN_CALLBACK = "https://api.mistify.test/oauth/callback"
LOOPBACK = "http://127.0.0.1:53682/callback"
COGNITO = "https://cognito.test/oauth2/authorize"
HMAC_KEY = b"fictional-hmac-key-for-unit-tests"
VERIFIER = "v" * 43


class FakeResponse:
    def __init__(self, status_code=200, body=None, text=None):
        self.status_code = status_code
        self._body = body
        self._text = text

    def json(self):
        if self._text is not None:
            return json.loads(self._text)
        return self._body


class FakeHttp:
    """Stands in for an async HTTP client. Records posts; never sends anything."""

    def __init__(self, response=None, error=None):
        self.response = response or FakeResponse(200, {"access_token": "cognito.access.token"})
        self.error = error
        self.posts = []

    async def post(self, url, *, data, headers):
        self.posts.append({"url": url, "data": dict(data), "headers": dict(headers)})
        if self.error is not None:
            raise self.error
        return self.response


def _exchange(http, **overrides):
    options = {
        "http": http,
        "token_endpoint": TOKEN_ENDPOINT,
        "client_id": CLIENT_ID,
    }
    options.update(overrides)
    return make_exchange(**options)


# ---- the exchange request -----------------------------------------------------------


@pytest.mark.asyncio
async def test_exchange_posts_code_redirect_uri_and_client_identity_to_the_token_endpoint():
    http = FakeHttp()
    exchange = _exchange(http)

    token = await exchange("cognito-code", OWN_CALLBACK)

    assert token == "cognito.access.token"
    assert len(http.posts) == 1
    post = http.posts[0]
    assert post["url"] == TOKEN_ENDPOINT
    assert post["data"] == {
        "grant_type": "authorization_code",
        "code": "cognito-code",
        "redirect_uri": OWN_CALLBACK,
        "client_id": CLIENT_ID,
    }


@pytest.mark.asyncio
async def test_public_client_sends_no_authorization_header():
    http = FakeHttp()

    await _exchange(http)("cognito-code", OWN_CALLBACK)

    assert "authorization" not in http.posts[0]["headers"]


@pytest.mark.asyncio
async def test_confidential_client_sends_basic_credentials_and_no_secret_in_the_form():
    http = FakeHttp()

    await _exchange(http, client_secret="fictional-client-secret")("cognito-code", OWN_CALLBACK)

    post = http.posts[0]
    expected = base64.b64encode(f"{CLIENT_ID}:fictional-client-secret".encode()).decode()
    assert post["headers"]["authorization"] == f"Basic {expected}"
    assert "fictional-client-secret" not in post["data"].values()


# ---- failures raise ------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 403, 500, 503])
async def test_non_200_status_raises(status):
    http = FakeHttp(response=FakeResponse(status, {"access_token": "must-not-be-used"}))

    with pytest.raises(ExchangeError, match=str(status)):
        await _exchange(http)("cognito-code", OWN_CALLBACK)


@pytest.mark.asyncio
async def test_transport_error_propagates_from_the_injected_client():
    http = FakeHttp(error=OSError("connection refused by the fake transport"))

    with pytest.raises(OSError):
        await _exchange(http)("cognito-code", OWN_CALLBACK)


@pytest.mark.asyncio
async def test_non_json_body_raises():
    http = FakeHttp(response=FakeResponse(200, text="<html>not json</html>"))

    with pytest.raises(ExchangeError, match="not JSON"):
        await _exchange(http)("cognito-code", OWN_CALLBACK)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"access_token": ""},
        {"access_token": None},
        {"access_token": 42},
        ["access_token", "x"],
    ],
)
async def test_response_without_a_string_access_token_raises(body):
    http = FakeHttp(response=FakeResponse(200, body))

    with pytest.raises(ExchangeError, match="access_token"):
        await _exchange(http)("cognito-code", OWN_CALLBACK)


# ---- configuration is checked at construction ------------------------------------


def test_token_endpoint_must_be_https():
    with pytest.raises(ValueError, match="https"):
        _exchange(FakeHttp(), token_endpoint="http://auth.cognito.test/oauth2/token")


def test_client_id_is_required():
    with pytest.raises(ValueError, match="client id"):
        _exchange(FakeHttp(), client_id="")


# ---- the callback answers 503 and does not reuse the sign-in ------------------------


def challenge_for(verifier):
    digest = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def _start_loopback_sign_in(proxy):
    """Run authorize for a loopback client; return the pending id and the callback cookie."""

    params = {
        "client_id": "client-abc",
        "response_type": "code",
        "redirect_uri": LOOPBACK,
        "code_challenge": challenge_for(VERIFIER),
        "code_challenge_method": "S256",
        "state": "client-state",
    }
    reply = proxy.authorize(params)
    assert reply.status == 303
    pending_id = parse_qs(urlsplit(dict(reply.headers)["location"]).query)["state"][0]
    set_cookie = next(value for name, value in reply.headers if name == "set-cookie")
    value = re.search(r"=([^;]+);", set_cookie).group(1)
    assert callback_cookie_name(pending_id) in set_cookie
    return pending_id, {callback_cookie_name(pending_id): value}


def _proxy(http):
    settings = OAuthSettings(
        hmac_key=HMAC_KEY,
        public_base_url="https://api.mistify.test",
        cognito_authorize_url=COGNITO,
        client_id="client-test",
        exchange=_exchange(http),
    )
    return OAuthProxy(settings, clock=lambda: 1000.0)


@pytest.mark.asyncio
async def test_callback_answers_503_when_the_exchange_fails_and_the_sign_in_is_not_reused():
    http = FakeHttp(response=FakeResponse(500, {}))
    proxy = _proxy(http)
    pending_id, cookies = _start_loopback_sign_in(proxy)

    first = await proxy.callback({"code": "cognito-code", "state": pending_id}, cookies)
    assert first.status == 503
    assert dict(first.headers)["retry-after"] == "5"
    assert len(http.posts) == 1

    # The sign-in was consumed before the exchange, so a retry cannot reuse it.
    second = await proxy.callback({"code": "cognito-code", "state": pending_id}, cookies)
    assert second.status == 400
    assert len(http.posts) == 1


@pytest.mark.asyncio
async def test_callback_answers_503_on_a_transport_error_from_the_exchange():
    http = FakeHttp(error=OSError("fake transport failure"))
    proxy = _proxy(http)
    pending_id, cookies = _start_loopback_sign_in(proxy)

    reply = await proxy.callback({"code": "cognito-code", "state": pending_id}, cookies)

    assert reply.status == 503


@pytest.mark.asyncio
async def test_callback_issues_a_code_carrying_the_exchanged_token():
    http = FakeHttp()
    proxy = _proxy(http)
    pending_id, cookies = _start_loopback_sign_in(proxy)

    reply = await proxy.callback({"code": "cognito-code", "state": pending_id}, cookies)

    assert reply.status == 303
    location = dict(reply.headers)["location"]
    assert location.startswith(LOOPBACK)
    issued_code = parse_qs(urlsplit(location).query)["code"][0]
    token_reply = proxy.token(
        {
            "grant_type": "authorization_code",
            "code": issued_code,
            "code_verifier": VERIFIER,
            "redirect_uri": LOOPBACK,
        }
    )
    assert token_reply.status == 200
    assert json.loads(token_reply.body) == {
        "access_token": "cognito.access.token",
        "token_type": "Bearer",
    }
    assert http.posts[0]["data"]["redirect_uri"] == OWN_CALLBACK

"""OAuth sign-in proxy: discovery, register, authorize, consent, callback, token.

Cognito is a fake exchange callable. The clock is injected. Everything runs
in-process through httpx's ASGI transport; no socket, no network, no database.
"""

import base64
import hashlib
import hmac
import re
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from prometheus_client import generate_latest

from src.mcpserver import oauth as oauth_module
from src.mcpserver.asgi import OAUTH_REQUEST_LIMIT, create_app
from src.mcpserver.authorizer import ALLOW, Decision
from src.mcpserver.oauth import OAuthSettings

HMAC_KEY = b"fictional-hmac-key-for-unit-tests"
VERIFIER = "v" * 43
LOOPBACK = "http://127.0.0.1:53682/callback"
LOCALHOST = "http://localhost:8765/cb?x=1"
ALLOWED = "https://chat.example.test/callback"
UNLISTED = "https://evil.example.test/callback"
COGNITO = "https://cognito.test/oauth2/authorize"
OWN_CALLBACK = "https://api.mistify.test/oauth/callback"


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Exchange:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    async def __call__(self, code, redirect_uri):
        self.calls.append((code, redirect_uri))
        if self.error is not None:
            raise self.error
        return "cognito.access.token"


class FakeAuthorizer:
    async def authorize(self, credential, key):
        return Decision(ALLOW)


def challenge_for(verifier):
    digest = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def sign(pending_id, nonce):
    message = f"consent:{pending_id}:{nonce}".encode()
    return hmac.new(HMAC_KEY, message, hashlib.sha256).hexdigest()


def authorize_params(redirect, challenge=None, state="client-state", **extra):
    params = {
        "client_id": "client-abc",
        "response_type": "code",
        "redirect_uri": redirect,
        "code_challenge": challenge or challenge_for(VERIFIER),
        "code_challenge_method": "S256",
        "state": state,
    }
    params.update(extra)
    return params


class Harness:
    def __init__(self, exchange=None, hmac_key=HMAC_KEY):
        self.clock = Clock()
        self.exchange = exchange or Exchange()
        settings = OAuthSettings(
            hmac_key=hmac_key,
            public_base_url="https://api.mistify.test",
            cognito_authorize_url=COGNITO,
            client_id="client-test",
            exchange=self.exchange,
            allowed_https_hosts=frozenset({"chat.example.test"}),
        )
        self.app = create_app(authorizer=FakeAuthorizer(), oauth=settings, clock=self.clock)

    def client(self):
        transport = httpx.ASGITransport(app=self.app, client=("198.51.100.7", 5555))
        return httpx.AsyncClient(
            transport=transport, base_url="https://api.mistify.test", follow_redirects=False
        )


def query_of(location):
    return {key: values[0] for key, values in parse_qs(urlsplit(location).query).items()}


def consent_fields(page):
    pending = re.search(r'name="pending" value="([^"]+)"', page).group(1)
    nonce = re.search(r'name="nonce" value="([^"]+)"', page).group(1)
    sig = re.search(r'name="sig" value="([^"]+)"', page).group(1)
    return pending, nonce, sig


def sample(name, **labels):
    for line in generate_latest().decode().splitlines():
        if line.startswith(name + "{") and all(f'{k}="{v}"' in line for k, v in labels.items()):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


async def start_loopback(client, redirect=LOOPBACK):
    response = await client.get("/oauth/authorize", params=authorize_params(redirect))
    assert response.status_code == 303
    return query_of(response.headers["location"])["state"]


async def complete_loopback(client, redirect=LOOPBACK):
    pending = await start_loopback(client, redirect)
    response = await client.get("/oauth/callback", params={"code": "cognito-code", "state": pending})
    assert response.status_code == 303
    return query_of(response.headers["location"])["code"]


# ---- discovery and registration -----------------------------------------------------


@pytest.mark.asyncio
async def test_discovery_lists_the_service_endpoints_and_s256():
    harness = Harness()
    async with harness.client() as client:
        response = await client.get("/.well-known/oauth-authorization-server")
    body = response.json()
    assert response.status_code == 200
    assert body["issuer"] == "https://api.mistify.test"
    assert body["authorization_endpoint"] == "https://api.mistify.test/oauth/authorize"
    assert body["token_endpoint"] == "https://api.mistify.test/oauth/token"
    assert body["registration_endpoint"] == "https://api.mistify.test/oauth/register"
    assert body["code_challenge_methods_supported"] == ["S256"]


@pytest.mark.asyncio
async def test_register_accepts_loopback_and_allowlisted_redirects():
    harness = Harness()
    async with harness.client() as client:
        response = await client.post(
            "/oauth/register", json={"redirect_uris": [LOOPBACK, ALLOWED]}
        )
    assert response.status_code == 201
    body = response.json()
    assert body["redirect_uris"] == [LOOPBACK, ALLOWED]
    assert body["token_endpoint_auth_method"] == "none"
    assert len(body["client_id"]) > 10


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        b"[]",
        b'{"redirect_uris": "http://127.0.0.1/cb"}',
        b'{"redirect_uris": []}',
        b'{"redirect_uris": [5]}',
        ('{"redirect_uris": ["%s"]}' % UNLISTED).encode(),
    ],
)
async def test_register_refuses_invalid_redirects(content):
    harness = Harness()
    async with harness.client() as client:
        response = await client.post("/oauth/register", content=content)
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_redirect_uri"


@pytest.mark.asyncio
async def test_discovery_rejects_post():
    harness = Harness()
    async with harness.client() as client:
        response = await client.post("/.well-known/oauth-authorization-server")
    assert response.status_code == 405


# ---- authorize ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_loopback_redirects_to_cognito_with_the_service_callback():
    harness = Harness()
    async with harness.client() as client:
        response = await client.get("/oauth/authorize", params=authorize_params(LOOPBACK))
    assert response.status_code == 303
    location = urlsplit(response.headers["location"])
    assert f"{location.scheme}://{location.netloc}{location.path}" == COGNITO
    query = query_of(response.headers["location"])
    assert query["redirect_uri"] == OWN_CALLBACK
    assert query["client_id"] == "client-test"
    assert query["response_type"] == "code"
    assert query["scope"] == "openid"
    assert len(query["state"]) > 20


@pytest.mark.asyncio
async def test_allowlisted_https_gets_a_consent_page_with_strict_binding_cookie():
    harness = Harness()
    async with harness.client() as client:
        response = await client.get("/oauth/authorize", params=authorize_params(ALLOWED))
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(f"{oauth_module.BINDING_COOKIE}=")
    for attribute in ("SameSite=Strict", "HttpOnly", "Secure", "Path=/oauth"):
        assert attribute in cookie
    pending, nonce, sig = consent_fields(response.text)
    assert cookie.split(";")[0] == f"{oauth_module.BINDING_COOKIE}={nonce}"
    assert sig == sign(pending, nonce)
    assert '<main data-kind="consent">' in response.text
    assert "Connect chat.example.test to Mistify" in response.text
    assert "chat.example.test</strong> is asking to use Mistify as you." in response.text
    assert 'class="action" type="submit"' in response.text
    assert "If you did not start this from a client, close this page." in response.text
    assert "<script" not in response.text.lower()
    assert "https://" not in response.text
    assert "http://" not in response.text


@pytest.mark.asyncio
async def test_consent_page_escapes_request_derived_host_once(monkeypatch):
    # The redirect validator normally rejects angle brackets in authorities.
    # Force admission here to exercise escaping at the HTML response boundary.
    monkeypatch.setattr(oauth_module, "_classify", lambda redirect, allowed: "allowlisted")
    harness = Harness()
    redirect = "https://<chat.example.test>/callback"
    async with harness.client() as client:
        response = await client.get("/oauth/authorize", params=authorize_params(redirect))

    assert response.status_code == 200
    assert "Connect &lt;chat.example.test&gt; to Mistify" in response.text
    assert "<strong>&lt;chat.example.test&gt;</strong> is asking to use Mistify as you." in response.text
    assert "&amp;lt;chat.example.test&amp;gt;" not in response.text
    assert "<script" not in response.text.lower()
    assert "https://" not in response.text
    assert "http://" not in response.text


@pytest.mark.asyncio
async def test_unlisted_callback_host_is_400():
    harness = Harness()
    async with harness.client() as client:
        response = await client.get("/oauth/authorize", params=authorize_params(UNLISTED))
    assert response.status_code == 400
    assert response.json()["error"] == "unlisted_redirect_host"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "redirect",
    [
        "http://127.0.0.1:53682/callback#fragment",
        "http://chat.example.test/callback",
        "",
    ],
)
async def test_redirects_that_are_not_loopback_or_allowlisted_https_are_400(redirect):
    harness = Harness()
    async with harness.client() as client:
        response = await client.get("/oauth/authorize", params=authorize_params(redirect))
    assert response.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"client_id": ""},
        {"response_type": "token"},
        {"code_challenge_method": "plain"},
        {"code_challenge": ""},
    ],
)
async def test_authorize_requires_pkce_s256_code_flow(overrides):
    harness = Harness()
    async with harness.client() as client:
        response = await client.get("/oauth/authorize", params=authorize_params(LOOPBACK, **overrides))
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"


@pytest.mark.asyncio
async def test_pending_store_at_capacity_is_503_and_stale_entries_are_pruned():
    harness = Harness()
    now = harness.clock.now
    store = harness.app.oauth._pending
    for index in range(oauth_module.PENDING_CAP):
        store[f"fresh-{index}"] = oauth_module._Pending(LOOPBACK, "", "c", now)
    async with harness.client() as client:
        full = await client.get("/oauth/authorize", params=authorize_params(LOOPBACK))
        assert full.status_code == 503
        assert full.headers["retry-after"] == "5"
        assert sample("mistify_mcp_oauth_total", step="authorize", outcome="full") >= 1

        harness.clock.now += oauth_module.PENDING_TTL_SECONDS + 1
        admitted = await client.get("/oauth/authorize", params=authorize_params(LOOPBACK))
    assert admitted.status_code == 303


# ---- consent ------------------------------------------------------------------------


async def open_consent(client):
    response = await client.get("/oauth/authorize", params=authorize_params(ALLOWED))
    pending, nonce, sig = consent_fields(response.text)
    return pending, nonce, sig


@pytest.mark.asyncio
async def test_consent_with_matching_cookie_and_hmac_redirects_to_cognito():
    harness = Harness()
    async with harness.client() as client:
        pending, nonce, sig = await open_consent(client)
        response = await client.post(
            "/oauth/consent",
            data={"pending": pending, "nonce": nonce, "sig": sig},
            headers={"cookie": f"{oauth_module.BINDING_COOKIE}={nonce}"},
        )
    assert response.status_code == 303
    assert query_of(response.headers["location"])["state"] == pending


@pytest.mark.asyncio
async def test_consent_without_binding_cookie_is_400():
    harness = Harness()
    async with harness.client() as client:
        pending, nonce, sig = await open_consent(client)
        client.cookies.clear()  # the jar kept the binding cookie from the consent page
        response = await client.post(
            "/oauth/consent", data={"pending": pending, "nonce": nonce, "sig": sig}
        )
    assert response.status_code == 400
    assert response.json()["error"] == "binding_cookie_missing"


@pytest.mark.asyncio
async def test_consent_with_mismatched_cookie_is_400():
    harness = Harness()
    async with harness.client() as client:
        pending, nonce, sig = await open_consent(client)
        response = await client.post(
            "/oauth/consent",
            data={"pending": pending, "nonce": nonce, "sig": sig},
            headers={"cookie": f"junk; {oauth_module.BINDING_COOKIE}=someone-else"},
        )
    assert response.status_code == 400
    assert response.json()["error"] == "binding_cookie_mismatch"


@pytest.mark.asyncio
async def test_consent_with_forged_hmac_is_400():
    harness = Harness()
    async with harness.client() as client:
        pending, nonce, _ = await open_consent(client)
        response = await client.post(
            "/oauth/consent",
            data={"pending": pending, "nonce": nonce, "sig": "0" * 64},
            headers={"cookie": f"{oauth_module.BINDING_COOKIE}={nonce}"},
        )
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_consent"


@pytest.mark.asyncio
async def test_consent_for_an_unknown_sign_in_is_400():
    harness = Harness()
    nonce = "n" * 43
    async with harness.client() as client:
        response = await client.post(
            "/oauth/consent",
            data={"pending": "nobody", "nonce": nonce, "sig": sign("nobody", nonce)},
            headers={"cookie": f"{oauth_module.BINDING_COOKIE}={nonce}"},
        )
    assert response.status_code == 400
    assert response.json()["error"] == "unknown_sign_in"


@pytest.mark.asyncio
async def test_consent_after_the_pending_window_is_400_expired():
    harness = Harness()
    async with harness.client() as client:
        pending, nonce, sig = await open_consent(client)
        harness.clock.now += oauth_module.PENDING_TTL_SECONDS + 1
        response = await client.post(
            "/oauth/consent",
            data={"pending": pending, "nonce": nonce, "sig": sig},
            headers={"cookie": f"{oauth_module.BINDING_COOKIE}={nonce}"},
        )
    assert response.status_code == 400
    assert response.json()["error"] == "expired_sign_in"


# ---- callback -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_loopback_callback_returns_a_single_use_code_to_the_client():
    exchange = Exchange()
    harness = Harness(exchange=exchange)
    async with harness.client() as client:
        code = await complete_loopback(client)
    assert exchange.calls[0][1] == OWN_CALLBACK
    assert code


@pytest.mark.asyncio
async def test_callback_keeps_existing_query_and_carries_the_client_state():
    harness = Harness()
    async with harness.client() as client:
        pending = await start_loopback(client, LOCALHOST)
        response = await client.get("/oauth/callback", params={"code": "c", "state": pending})
    location = query_of(response.headers["location"])
    assert location["x"] == "1"
    assert location["state"] == "client-state"
    assert "code" in location


@pytest.mark.asyncio
async def test_allowlisted_sign_in_needs_consent_before_the_callback_completes():
    harness = Harness()
    async with harness.client() as client:
        pending, _, _ = await open_consent(client)
        response = await client.get("/oauth/callback", params={"code": "c", "state": pending})
    assert response.status_code == 400
    assert response.json()["error"] == "consent_required"


@pytest.mark.asyncio
async def test_allowlisted_sign_in_completes_after_consent():
    harness = Harness()
    async with harness.client() as client:
        pending, nonce, sig = await open_consent(client)
        await client.post(
            "/oauth/consent",
            data={"pending": pending, "nonce": nonce, "sig": sig},
            headers={"cookie": f"{oauth_module.BINDING_COOKIE}={nonce}"},
        )
        response = await client.get("/oauth/callback", params={"code": "c", "state": pending})
    assert response.status_code == 303
    assert "code" in query_of(response.headers["location"])


@pytest.mark.asyncio
async def test_callback_refuses_errors_unknown_state_and_missing_code():
    harness = Harness()
    async with harness.client() as client:
        pending = await start_loopback(client)
        with_error = await client.get(
            "/oauth/callback", params={"error": "access_denied", "state": pending}
        )
        pending = await start_loopback(client)
        no_code = await client.get("/oauth/callback", params={"state": pending})
        unknown = await client.get("/oauth/callback", params={"code": "c", "state": "nope"})
    for response in (with_error, no_code, unknown):
        assert response.status_code == 400
        assert response.json()["error"] == "sign_in_failed"


@pytest.mark.asyncio
async def test_callback_for_an_expired_sign_in_is_400():
    harness = Harness()
    async with harness.client() as client:
        pending = await start_loopback(client)
        harness.clock.now += oauth_module.PENDING_TTL_SECONDS + 1
        response = await client.get("/oauth/callback", params={"code": "c", "state": pending})
    assert response.status_code == 400
    assert response.json()["error"] == "expired_sign_in"


@pytest.mark.asyncio
async def test_cognito_failure_is_503_and_the_sign_in_is_not_reused():
    harness = Harness(exchange=Exchange(error=ConnectionError("cognito unreachable")))
    async with harness.client() as client:
        pending = await start_loopback(client)
        response = await client.get("/oauth/callback", params={"code": "c", "state": pending})
        retry = await client.get("/oauth/callback", params={"code": "c", "state": pending})
    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert retry.status_code == 400


@pytest.mark.asyncio
async def test_code_store_at_capacity_is_503_and_stale_codes_are_pruned():
    harness = Harness()
    now = harness.clock.now
    codes = harness.app.oauth._codes
    for index in range(oauth_module.CODE_CAP):
        codes[f"fresh-{index}"] = oauth_module._Issued("t", "c", LOOPBACK, now)
    async with harness.client() as client:
        pending = await start_loopback(client)
        full = await client.get("/oauth/callback", params={"code": "c", "state": pending})
        assert full.status_code == 503
        assert sample("mistify_mcp_oauth_total", step="callback", outcome="full") >= 1

        harness.clock.now += oauth_module.CODE_TTL_SECONDS + 1
        pending = await start_loopback(client)
        admitted = await client.get("/oauth/callback", params={"code": "c", "state": pending})
    assert admitted.status_code == 303


# ---- token --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_token_exchange_with_the_pkce_verifier_yields_the_access_token():
    harness = Harness()
    async with harness.client() as client:
        code = await complete_loopback(client)
        response = await client.post(
            "/oauth/token",
            data={
                "grant_type": "authorization_code",
                "code": code,
                "code_verifier": VERIFIER,
                "redirect_uri": LOOPBACK,
            },
        )
    assert response.status_code == 200
    assert response.json() == {"access_token": "cognito.access.token", "token_type": "Bearer"}


@pytest.mark.asyncio
async def test_replayed_code_is_refused():
    harness = Harness()
    async with harness.client() as client:
        code = await complete_loopback(client)
        form = {
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": VERIFIER,
            "redirect_uri": LOOPBACK,
        }
        first = await client.post("/oauth/token", data=form)
        second = await client.post("/oauth/token", data=form)
    assert first.status_code == 200
    assert second.status_code == 400
    assert sample("mistify_mcp_oauth_total", step="token", outcome="replayed") >= 1


@pytest.mark.asyncio
async def test_expired_code_is_refused():
    harness = Harness()
    async with harness.client() as client:
        code = await complete_loopback(client)
        harness.clock.now += oauth_module.CODE_TTL_SECONDS + 1
        response = await client.post(
            "/oauth/token",
            data={
                "grant_type": "authorization_code",
                "code": code,
                "code_verifier": VERIFIER,
                "redirect_uri": LOOPBACK,
            },
        )
    assert response.status_code == 400
    assert sample("mistify_mcp_oauth_total", step="token", outcome="expired") >= 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"grant_type": "password"},
        {"code": "never-issued"},
        {"redirect_uri": "http://127.0.0.1:1/other"},
        {"code_verifier": "w" * 43},
        {"code_verifier": "short"},
        {"code_verifier": "v" * 129},
    ],
)
async def test_token_refuses_bad_grant_redirect_or_verifier(changes):
    harness = Harness()
    async with harness.client() as client:
        code = await complete_loopback(client)
        form = {
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": VERIFIER,
            "redirect_uri": LOOPBACK,
        }
        form.update(changes)
        response = await client.post("/oauth/token", data=form)
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_pkce_check_rejects_a_verifier_that_matches_no_challenge_of_the_right_length():
    harness = Harness()
    long_verifier = "v" * 129
    async with harness.client() as client:
        pending = await start_loopback(client, LOOPBACK)
        code_response = await client.get(
            "/oauth/callback", params={"code": "c", "state": pending}
        )
        code = query_of(code_response.headers["location"])["code"]
        response = await client.post(
            "/oauth/token",
            data={
                "grant_type": "authorization_code",
                "code": code,
                "code_verifier": long_verifier,
                "redirect_uri": LOOPBACK,
            },
        )
    assert response.status_code == 400
    assert oauth_module._pkce_matches(long_verifier, challenge_for(long_verifier)) is False


# ---- unconfigured ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_without_hmac_key_every_oauth_route_answers_503():
    harness = Harness(hmac_key=None)
    async with harness.client() as client:
        discovery = await client.get("/.well-known/oauth-authorization-server")
        authorize = await client.get("/oauth/authorize", params=authorize_params(LOOPBACK))
    assert harness.app.oauth is None
    for response in (discovery, authorize):
        assert response.status_code == 503
        assert response.headers["retry-after"] == "5"


# ---- redirect URIs a browser would read differently ------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "redirect",
    [
        "http://evil.example\\@127.0.0.1/cb",
        "https://evil.example\\@chat.example.test/cb",
        "http://127.0.0.1\\@evil.example/cb",
        "https://user@chat.example.test/cb",
        "https://user:pw@chat.example.test/cb",
        "http://@127.0.0.1/cb",
        "http://127.0.0.1 /cb",
        " http://127.0.0.1/cb",
        "http://127.0.\t0.1/cb",
        "http://127.0.0.1/cb\r\nx: y",
        "http://127.0.0.1/cb\x00",
        "http://127.0.0.1/é",
        "http://127.0.0.1/中",
        "http://%31%32%37.0.0.1/cb",
        "http://127.0.0.1:99999/cb",
        "http://127.0.0.1/cb#",
        "http://[bad",
        "http:127.0.0.1/cb",
    ],
)
async def test_ambiguous_or_malformed_redirects_are_400_on_authorize_and_register(redirect):
    harness = Harness()
    async with harness.client() as client:
        authorize = await client.get("/oauth/authorize", params=authorize_params(redirect))
        register = await client.post("/oauth/register", json={"redirect_uris": [redirect]})
    assert authorize.status_code == 400
    assert authorize.json()["error"] == "unlisted_redirect_host"
    assert register.status_code == 400
    assert harness.app.oauth._pending == {}


@pytest.mark.asyncio
async def test_ipv6_loopback_is_accepted():
    harness = Harness()
    async with harness.client() as client:
        response = await client.get(
            "/oauth/authorize", params=authorize_params("http://[::1]:8765/cb")
        )
    assert response.status_code == 303


@pytest.mark.asyncio
async def test_deeply_nested_registration_body_is_400():
    harness = Harness()
    async with harness.client() as client:
        response = await client.post("/oauth/register", content=b"[" * 100_000)
    assert response.status_code == 400


# ---- the callback is bound to one browser ----------------------------------------------


@pytest.mark.asyncio
async def test_redirect_to_cognito_sets_a_lax_callback_cookie():
    harness = Harness()
    async with harness.client() as client:
        response = await client.get("/oauth/authorize", params=authorize_params(LOOPBACK))
    pending = query_of(response.headers["location"])["state"]
    cookie = response.headers["set-cookie"]
    assert cookie.startswith(oauth_module.callback_cookie_name(pending) + "=")
    for attribute in ("SameSite=Lax", "HttpOnly", "Secure", "Path=/oauth"):
        assert attribute in cookie


@pytest.mark.asyncio
async def test_callback_from_another_browser_is_400_and_does_not_cancel_the_sign_in():
    """The attacker starts and consents, then sends the Cognito URL to a victim."""

    harness = Harness()
    async with harness.client() as attacker, harness.client() as victim:
        pending, nonce, sig = await open_consent(attacker)
        await attacker.post("/oauth/consent", data={"pending": pending, "nonce": nonce, "sig": sig})
        params = {"code": "victim-code", "state": pending}
        unbound = await victim.get("/oauth/callback", params=params)
        name = oauth_module.callback_cookie_name(pending)
        forged = await victim.get(
            "/oauth/callback", params=params, headers={"cookie": f"{name}=guess"}
        )
        assert harness.exchange.calls == []
        own = await attacker.get("/oauth/callback", params={"code": "c", "state": pending})
    assert unbound.status_code == 400
    assert unbound.json()["error"] == "binding_cookie_missing"
    assert forged.status_code == 400
    assert forged.json()["error"] == "binding_cookie_mismatch"
    assert "location" not in unbound.headers
    assert own.status_code == 303


@pytest.mark.asyncio
async def test_two_sign_ins_in_one_browser_both_complete():
    harness = Harness()
    async with harness.client() as client:
        first = await start_loopback(client)
        second = await start_loopback(client)
        for pending in (first, second):
            response = await client.get("/oauth/callback", params={"code": "c", "state": pending})
            assert response.status_code == 303


# ---- request limit on the unauthenticated routes ----------------------------------------


@pytest.mark.asyncio
async def test_oauth_routes_are_429_after_the_per_client_request_limit():
    harness = Harness()
    async with harness.client() as client:
        for _ in range(OAUTH_REQUEST_LIMIT):
            assert (await client.post("/oauth/register", content=b"{}")).status_code == 400
        limited = await client.get("/oauth/authorize", params=authorize_params(LOOPBACK))
        discovery = await client.get("/.well-known/oauth-authorization-server")
        assert limited.status_code == 429
        assert limited.headers["retry-after"] == "600"
        assert harness.app.oauth._pending == {}
        assert discovery.status_code == 200

        harness.clock.now += 601
        admitted = await client.get("/oauth/authorize", params=authorize_params(LOOPBACK))
    assert admitted.status_code == 303

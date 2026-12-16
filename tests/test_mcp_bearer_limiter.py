"""Bearer routing by shape, the failed sign-in limiter and the Authorize port.

Pure unit tests: no network, no socket, no database. Clocks are injected.
"""

import asyncio

import pytest

from src.mcpserver import authorizer as authorizer_module
from src.mcpserver import bearer
from src.mcpserver.authorizer import (
    ALLOW,
    DENY,
    LOCAL_TARGET,
    PRODUCTION_TARGET,
    AuthorizerUnavailable,
    Decision,
    UnavailableAuthorizer,
    build_authorizer,
    select_target,
)
from src.mcpserver.gate import Gate
from src.mcpserver.limiter import FailureLimiter

PAT = "pmp_pat_" + "A" * 43
JWT = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ4In0.c2lnbmF0dXJl"


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


# ---- bearer routing -----------------------------------------------------------


def test_missing_header_is_none_kind():
    assert bearer.route(None) == bearer.BearerRoute(bearer.NONE)


def test_jwt_shaped_token_routes_to_jwt_unchanged():
    assert bearer.route(f"Bearer {JWT}") == bearer.BearerRoute(bearer.JWT, JWT)


def test_scheme_is_case_insensitive():
    assert bearer.route(f"bearer {JWT}").kind == bearer.JWT


def test_valid_pat_routes_to_pat_unchanged():
    assert bearer.route(f"Bearer {PAT}") == bearer.BearerRoute(bearer.PAT, PAT)


@pytest.mark.parametrize(
    "value",
    [
        "pmp_pat_" + "A" * 42,  # one character short
        "pmp_pat_" + "A" * 44,  # one character long
        "pmp_pat_" + "A" * 42 + "+",  # '+' is not base64url
        "pmp_pat_" + "A" * 42 + "=",  # padding is not base64url
        "pmp_pat_",  # no body
    ],
)
def test_pat_prefix_with_wrong_body_is_rejected(value):
    assert bearer.route(f"Bearer {value}").kind == bearer.REJECTED


@pytest.mark.parametrize(
    "header",
    [
        "",  # empty header
        "Bearer",  # no token
        "Basic dXNlcjpwYXNz",  # other scheme
        f"Bearer {JWT} extra",  # too many parts
        "Bearer opaque-token-without-dots",  # neither JWT nor PAT
        "Bearer a.b.c d",  # space inside the token
    ],
)
def test_other_shapes_are_rejected(header):
    assert bearer.route(header).kind == bearer.REJECTED


# ---- failed sign-in limiter ---------------------------------------------------


def test_limiter_allows_until_the_tenth_failure_then_blocks():
    clock = Clock()
    limiter = FailureLimiter(clock=clock)
    assert limiter.retry_after("client-a") is None
    for _ in range(9):
        limiter.record_failure("client-a")
    assert limiter.retry_after("client-a") is None
    limiter.record_failure("client-a")
    assert limiter.retry_after("client-a") == 600


def test_limiter_blocks_are_per_client():
    clock = Clock()
    limiter = FailureLimiter(limit=2, clock=clock)
    limiter.record_failure("client-a")
    limiter.record_failure("client-a")
    assert limiter.retry_after("client-a") is not None
    assert limiter.retry_after("client-b") is None


def test_limiter_releases_after_the_window_passes():
    clock = Clock()
    limiter = FailureLimiter(limit=2, window=600, clock=clock)
    limiter.record_failure("client-a")
    clock.now += 100
    limiter.record_failure("client-a")
    assert limiter.retry_after("client-a") == 500
    clock.now += 501  # the first failure leaves the window; one failure remains
    assert limiter.retry_after("client-a") is None
    limiter.record_failure("client-a")  # two failures again, the newest 501 s in
    assert limiter.retry_after("client-a") == 99


def test_limiter_retry_after_counts_down_to_the_oldest_failure():
    clock = Clock()
    limiter = FailureLimiter(limit=1, window=10, clock=clock)
    limiter.record_failure("client-a")
    clock.now += 9.5
    assert limiter.retry_after("client-a") == 1  # never below one second


def test_limiter_forgets_clients_whose_failures_all_expired():
    clock = Clock()
    limiter = FailureLimiter(limit=2, window=10, clock=clock)
    limiter.record_failure("client-a")
    clock.now += 11
    assert limiter.retry_after("client-a") is None
    assert "client-a" not in limiter._failures


def test_limiter_unknown_client_has_no_failures():
    assert FailureLimiter(clock=Clock()).retry_after("nobody") is None


def test_limiter_defaults_use_the_documented_limit_and_window():
    limiter = FailureLimiter()
    assert limiter._limit == 10
    assert limiter._window == 600


# ---- Authorize port and target selection --------------------------------------


def test_production_targets_the_pompeii_host_over_tls():
    assert select_target("production") == PRODUCTION_TARGET
    assert PRODUCTION_TARGET.address == "api.pompeii.gaulatti.com:443"
    assert PRODUCTION_TARGET.tls is True


def test_local_targets_the_host_gateway_in_plaintext():
    assert select_target("local") == LOCAL_TARGET
    assert LOCAL_TARGET.address == "host.docker.internal:50087"
    assert LOCAL_TARGET.tls is False


@pytest.mark.parametrize("environment", [None, "", "staging", "PRODUCTION"])
def test_unset_or_unknown_environment_selects_no_target(environment):
    assert select_target(environment) is None


def test_unavailable_authorizer_fails_closed():
    with pytest.raises(AuthorizerUnavailable):
        asyncio.run(UnavailableAuthorizer().authorize("token", "key"))


def test_authorizer_port_is_a_bodiless_protocol():
    # The Protocol method only declares the contract; calling it grants nothing.
    assert asyncio.run(authorizer_module.Authorizer.authorize(None, "token", "key")) is None


def test_build_authorizer_without_target_is_unavailable():
    built = build_authorizer(None, connect=lambda target: pytest.fail("must not connect"))
    assert isinstance(built, UnavailableAuthorizer)


def test_build_authorizer_without_connector_is_unavailable():
    built = build_authorizer("production", connect=None)
    assert isinstance(built, UnavailableAuthorizer)


def test_build_authorizer_connects_to_the_selected_target():
    seen = []

    class Connected:
        async def authorize(self, credential, key):
            return Decision(ALLOW)

    def connect(target):
        seen.append(target)
        return Connected()

    built = build_authorizer("local", connect=connect)
    assert seen == [LOCAL_TARGET]
    assert asyncio.run(built.authorize("t", "k")).outcome == authorizer_module.ALLOW


def test_limiter_drops_expired_clients_that_never_return():
    clock = Clock()
    limiter = FailureLimiter(clock=clock)
    limiter.record_failure("gone")
    clock.now += 601
    limiter.record_failure("new")
    assert list(limiter._failures) == ["new"]


def test_limiter_tracks_a_bounded_number_of_clients_oldest_dropped_first():
    limiter = FailureLimiter(clock=Clock(), max_clients=2)
    for client in ("a", "b", "a", "c"):
        limiter.record_failure(client)
    assert list(limiter._failures) == ["a", "c"]


class SlowAuthorizer:
    """Holds every call open until the test releases it."""

    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = 0
        self.gate = asyncio.Event()

    async def authorize(self, credential, key):
        self.calls += 1
        await self.gate.wait()
        return Decision(self.outcome)


async def burst(outcome, size, cancel=0):
    slow = SlowAuthorizer(outcome)
    limiter = FailureLimiter(clock=Clock())
    gate = Gate(slow, limiter)
    tasks = [
        asyncio.create_task(gate.admit(f"Bearer {JWT}", "client", "key")) for _ in range(size)
    ]
    for _ in range(3):
        await asyncio.sleep(0)
    for task in tasks[size - cancel :]:
        task.cancel()
    held = slow.calls
    slow.gate.set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert limiter._in_flight == {} and limiter._waiters == {}
    return held, slow.calls, [getattr(result, "status", None) for result in results]


def test_concurrent_bad_tokens_cannot_pass_the_limit():
    held, calls, statuses = asyncio.run(burst(DENY, 25))
    assert (held, calls) == (10, 10)
    assert statuses.count(403) == 10 and statuses.count(429) == 15


def test_concurrent_good_tokens_wait_for_a_slot_and_are_all_admitted():
    held, calls, statuses = asyncio.run(burst(ALLOW, 25))
    assert (held, calls) == (10, 25)
    assert statuses == [200] * 25


def test_cancelled_waiter_leaves_no_slot_behind():
    held, calls, statuses = asyncio.run(burst(ALLOW, 12, cancel=1))
    assert (held, calls) == (10, 11)
    assert statuses == [200] * 11 + [None]

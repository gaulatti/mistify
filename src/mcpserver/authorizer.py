"""The Pompeii Authorize port and MISTIFY_ENVIRONMENT target selection.

No generated Pompeii client exists in this repository. `build_authorizer` fails
closed: unless a target is selected and a connector is injected, every
credential is refused with a 503 by the gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

ALLOW = "allow"
DENY = "deny"
UNDECIDED = "undecided"


@dataclass(frozen=True)
class Decision:
    outcome: str
    # Who Authorize says the credential belongs to; never the credential itself.
    caller: str = ""


class AuthorizerUnavailable(Exception):
    """Raised when no Authorize backend is configured or reachable."""


class Authorizer(Protocol):
    async def authorize(self, credential: str, key: str) -> Decision: ...


@dataclass(frozen=True)
class Target:
    address: str
    tls: bool


PRODUCTION_TARGET = Target("api.pompeii.gaulatti.com:443", tls=True)
LOCAL_TARGET = Target("host.docker.internal:50087", tls=False)
_TARGETS = {"production": PRODUCTION_TARGET, "local": LOCAL_TARGET}


def select_target(environment: str | None) -> Target | None:
    """Return the Pompeii target for MISTIFY_ENVIRONMENT; unset or unknown is None."""

    return _TARGETS.get(environment) if environment is not None else None


class UnavailableAuthorizer:
    async def authorize(self, credential: str, key: str) -> Decision:
        raise AuthorizerUnavailable("no Pompeii authorizer is configured")


def build_authorizer(
    environment: str | None,
    connect: Callable[[Target], Authorizer] | None,
) -> Authorizer:
    target = select_target(environment)
    if target is None or connect is None:
        return UnavailableAuthorizer()
    return connect(target)

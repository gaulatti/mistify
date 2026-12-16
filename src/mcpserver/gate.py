"""Admission for POST /mcp: 401, 403, 429 or 503, otherwise admitted.

The gate calls Authorize once per credential-bearing request, with the credential
unchanged. A missing, malformed or rate-limited credential never reaches Authorize.
Only a presented credential that is malformed or denied counts toward the limit.
An Authorize call holds a limiter slot, so a concurrent burst cannot pass the limit.
"""

from __future__ import annotations

from dataclasses import dataclass

from src import metrics
from src.mcpserver import bearer
from src.mcpserver.authorizer import ALLOW, DENY, Authorizer
from src.mcpserver.limiter import FailureLimiter

RETRY_AFTER_UNAVAILABLE = 5


@dataclass(frozen=True)
class Verdict:
    status: int
    error: str = ""
    detail: str = ""
    principal: str = ""
    caller: str = ""
    retry_after: int | None = None


def _rate_limited(credential: str, retry_after: int) -> Verdict:
    return _refuse(
        429, "rate_limited", credential, "rate_limited",
        "too many failed sign-ins", retry_after,
    )


def _refuse(
    status: int,
    outcome: str,
    credential: str,
    error: str,
    detail: str,
    retry_after: int | None = None,
) -> Verdict:
    metrics.record_mcp_auth(outcome, credential)
    return Verdict(status, error=error, detail=detail, retry_after=retry_after)


class Gate:
    def __init__(self, authorizer: Authorizer, limiter: FailureLimiter) -> None:
        self._authorizer = authorizer
        self._limiter = limiter

    async def admit(self, authorization: str | None, client: str, key: str) -> Verdict:
        found = bearer.route(authorization)
        if found.kind == bearer.NONE:
            return _refuse(401, "missing", "none", "unauthorized", "missing bearer credential")

        retry = self._limiter.retry_after(client)
        if retry is not None:
            return _rate_limited(found.kind, retry)

        if found.kind == bearer.REJECTED:
            self._limiter.record_failure(client)
            return _refuse(401, "malformed", "rejected", "unauthorized", "malformed bearer credential")

        retry = await self._limiter.reserve(client)
        if retry is not None:
            return _rate_limited(found.kind, retry)
        try:
            return await self._decide(found, client, key)
        finally:
            self._limiter.release(client)

    async def _decide(self, found: bearer.BearerRoute, client: str, key: str) -> Verdict:
        try:
            decision = await self._authorizer.authorize(found.token, key)
        except Exception:
            return _refuse(
                503, "unavailable", found.kind, "temporarily_unavailable",
                "authorization service unavailable", RETRY_AFTER_UNAVAILABLE,
            )

        if decision.outcome == ALLOW:
            metrics.record_mcp_auth("allowed", found.kind)
            return Verdict(200, principal=found.kind, caller=decision.caller)
        if decision.outcome == DENY:
            self._limiter.record_failure(client)
            return _refuse(
                403, "denied", found.kind, "forbidden",
                f"credential lacks required key {key}",
            )
        return _refuse(
            503, "undecided", found.kind, "temporarily_unavailable",
            "authorization undecided", RETRY_AFTER_UNAVAILABLE,
        )

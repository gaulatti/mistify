"""Bearer credential routing by shape. No network, no Authorize call here.

- Missing header: kind "none" (401 with a Bearer challenge, no Authorize call).
- JWT-shaped token (three base64url segments): kind "jwt", passed to Authorize unchanged.
- pmp_pat_ plus exactly 43 base64url characters: kind "pat", passed unchanged.
- Any other pmp_pat_ value, or any other shape: kind "rejected" (401, no Authorize call).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NONE = "none"
JWT = "jwt"
PAT = "pat"
REJECTED = "rejected"

PAT_PREFIX = "pmp_pat_"
_PAT = re.compile(r"pmp_pat_[A-Za-z0-9_-]{43}")
_JWT = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class BearerRoute:
    kind: str
    token: str | None = None


def route(authorization: str | None) -> BearerRoute:
    if authorization is None:
        return BearerRoute(NONE)
    parts = authorization.split(" ")
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return BearerRoute(REJECTED)
    token = parts[1]
    if token.startswith(PAT_PREFIX):
        return BearerRoute(PAT, token) if _PAT.fullmatch(token) else BearerRoute(REJECTED)
    if _JWT.fullmatch(token):
        return BearerRoute(JWT, token)
    return BearerRoute(REJECTED)

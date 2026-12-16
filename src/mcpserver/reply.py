"""HTTP replies produced by the MCP ASGI app. Plain data, no framework import."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable

NO_STORE = ("cache-control", "no-store")


@dataclass(frozen=True)
class Reply:
    status: int
    body: bytes = b""
    headers: tuple[tuple[str, str], ...] = ()

    @classmethod
    def json(
        cls, status: int, payload: Any, headers: Iterable[tuple[str, str]] = ()
    ) -> "Reply":
        body = json.dumps(payload, sort_keys=True).encode()
        return cls(status, body, (("content-type", "application/json"), NO_STORE, *headers))

    @classmethod
    def html(cls, status: int, text: str, headers: Iterable[tuple[str, str]] = ()) -> "Reply":
        return cls(
            status,
            text.encode(),
            (("content-type", "text/html; charset=utf-8"), NO_STORE, *headers),
        )

    @classmethod
    def redirect(cls, location: str, headers: Iterable[tuple[str, str]] = ()) -> "Reply":
        return cls(303, b"", (("location", location), NO_STORE, *headers))

    @classmethod
    def empty(cls, status: int, headers: Iterable[tuple[str, str]] = ()) -> "Reply":
        return cls(status, b"", tuple(headers))

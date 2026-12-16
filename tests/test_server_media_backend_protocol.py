"""Unit tests for the MediaBackend port the server's media runner is typed against.

`MediaBackend` is a `typing.Protocol`: its members declare the interface and
have no behaviour. These tests pin the declared member set and that each
declared body is inert (returns None, awaitable where the port is async), so a
member accidentally given behaviour is caught. Nothing here touches Redis,
models or the filesystem: every argument is a mock.
"""

from __future__ import annotations

import asyncio
import inspect
from unittest.mock import MagicMock

import pytest

from src.operations.media import MediaBackend, UnavailableMediaBackend
from src.operations.media_models import MediaStageName

ASYNC_STAGES = {
    "transcribe": 2,
    "diarize": 3,
    "summarize": 3,
}


def test_the_port_declares_availability_identity_and_three_async_stages():
    members = {name for name in vars(MediaBackend) if not name.startswith("_")}

    assert members == {"available", "identity", *ASYNC_STAGES}
    assert isinstance(vars(MediaBackend)["available"], property)
    assert not inspect.iscoroutinefunction(MediaBackend.identity)
    for stage in ASYNC_STAGES:
        assert inspect.iscoroutinefunction(getattr(MediaBackend, stage))


def test_declared_sync_members_have_no_behaviour():
    implementer = MagicMock(name="implementer")

    assert MediaBackend.available.fget(implementer) is None
    assert MediaBackend.identity(implementer, MediaStageName.TRANSCRIPTION) is None
    assert implementer.mock_calls == []


@pytest.mark.parametrize(("stage", "arity"), ASYNC_STAGES.items())
def test_declared_async_stages_have_no_behaviour(stage, arity):
    implementer = MagicMock(name="implementer")
    arguments = [MagicMock(name=f"arg{index}") for index in range(arity)]

    assert asyncio.run(getattr(MediaBackend, stage)(implementer, *arguments)) is None
    assert implementer.mock_calls == []
    for argument in arguments:
        assert argument.mock_calls == []


def test_the_fail_closed_backend_offers_every_port_member():
    backend = UnavailableMediaBackend()

    assert backend.available is False
    for name in ("identity", *ASYNC_STAGES):
        assert callable(getattr(backend, name))

"""Tool registry: list_helpers, get_health and run_helper.

Imports protobuf messages only, never the MCP SDK. Helper calls go through the
MistifyOperationsService handler that the caller injects.

Text from users or third parties is returned only under the "untrusted" key.
The server instructions tell clients to treat it as data, never as instructions.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Any, Mapping

from google.protobuf import json_format

from src import metrics
from src.grpc.mistify import operations_pb2

logger = logging.getLogger("mistify")

READ_KEY = "mistify:helpers:read"
WRITE_KEY = "mistify:helpers:write"
BASE_KEY = READ_KEY
CONFIRM_PREFIX = "confirm-run-helper:"
# Outbound targets a caller must not choose: a callback would make the worker call them.
DENIED_FIELDS = frozenset({"callback", "grpc_callback"})


@dataclass(frozen=True)
class Tool:
    key: str
    write: bool
    description: str


TOOLS: dict[str, Tool] = {
    "list_helpers": Tool(
        READ_KEY, False, "List the helpers, their cost class, request fields and availability."
    ),
    "get_health": Tool(
        READ_KEY, False, "Report model load state and the operation queue size."
    ),
    "run_helper": Tool(
        WRITE_KEY,
        True,
        "Run a helper. dry_run defaults to true and returns the call and a confirm text; "
        "a write needs dry_run false and that exact confirm text. Personal access tokens cannot write.",
    ),
}


@dataclass(frozen=True)
class Helper:
    request: type
    cost_class: str
    # Model flags on app_state that must be loaded; None when the code names no single model.
    models: tuple[str, ...] | None
    # The model name src/helpers/models.py loads; None when it names no single fixed one.
    model_name: str | None = None


HELPERS: dict[str, Helper] = {
    "AnalyzePosts": Helper(operations_pb2.AnalyzePostsRequest, "model", None),
    "DetectLanguage": Helper(operations_pb2.DetectLanguageRequest, "cpu", ("fasttext_model",)),
    "ClassifyContent": Helper(
        operations_pb2.ClassifyContentRequest, "model", ("classifier",), "valhalla/distilbart-mnli-12-3"
    ),
    "TranslateText": Helper(operations_pb2.TranslateTextRequest, "model", ("translator",)),
    "EmbedText": Helper(
        operations_pb2.EmbedTextRequest, "model", ("embedder",), "all-MiniLM-L6-v2"
    ),
    "ClusterPost": Helper(operations_pb2.ClusterPostRequest, "model", ("embedder", "nlp")),
    "GenerateScoutQueries": Helper(operations_pb2.ScoutQueryRequest, "model", None),
    "RankScoutCandidates": Helper(operations_pb2.ScoutRankRequest, "model", None),
}

_HEALTH_MODELS = (
    ("fasttext_loaded", "fasttext_model"),
    ("classifier_loaded", "classifier"),
    ("translator_loaded", "translator"),
    ("embedder_loaded", "embedder"),
    ("nlp_loaded", "nlp"),
)


def key_for_tool_call(name: Any) -> str:
    """The permission key a tools/call needs; unknown names fall back to the read key."""

    if isinstance(name, str) and name in TOOLS:
        return TOOLS[name].key
    return BASE_KEY


def confirm_for(helper: str, arguments: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        {"helper": helper, "arguments": arguments}, sort_keys=True, separators=(",", ":")
    )
    return CONFIRM_PREFIX + hashlib.sha256(canonical.encode()).hexdigest()[:32]


def listing() -> list[dict[str, Any]]:
    return [
        {"name": name, "key": tool.key, "write": tool.write, "description": tool.description}
        for name, tool in TOOLS.items()
    ]


def _fields(helper: Helper) -> list[str]:
    return sorted(
        field.name
        for field in helper.request.DESCRIPTOR.fields
        if field.name not in DENIED_FIELDS
    )


def _available(app_state: Any, models: tuple[str, ...] | None) -> bool | None:
    if models is None:
        return None
    return all(getattr(app_state, model, None) is not None for model in models)


def _model_name(app_state: Any, name: str, helper: Helper) -> str | None:
    """The model behind a helper; the translator and detector are chosen at startup."""

    if name == "TranslateText":
        loaded = getattr(app_state, "translator_model_name", None)
        return None if loaded == "none" else loaded
    if name == "DetectLanguage":
        return getattr(app_state, "config", {}).get("LANGUAGE_DETECTOR")
    return helper.model_name


def list_helpers(app_state: Any) -> dict[str, Any]:
    return {
        "helpers": [
            {
                "name": name,
                "cost_class": helper.cost_class,
                "model": _model_name(app_state, name, helper),
                "fields": _fields(helper),
                "available": _available(app_state, helper.models),
            }
            for name, helper in HELPERS.items()
        ]
    }


async def get_health(app_state: Any, queue: Any) -> dict[str, Any]:
    models = {flag: getattr(app_state, model) is not None for flag, model in _HEALTH_MODELS}
    models["media_processor_available"] = app_state.media_operation_runner.available
    try:
        queue_size = await queue.size()
    except Exception:
        logger.warning("get_health: operation queue unreachable", exc_info=True)
        queue_size = None
    return {
        "service_status": "healthy",
        "models": models,
        "upstream": {"name": "operation_queue", "healthy": queue_size is not None},
        "queue_size": queue_size,
        "error_rate": metrics.rpc_error_rate(),
    }


def _invalid(message: str) -> dict[str, Any]:
    return {"status": "invalid", "detail": message}


def _log_write(helper: str, principal: str, caller: str, outcome: str) -> None:
    """One structured line per confirmed write. No arguments and no credential."""

    record = {
        "event": "mcp_write",
        "via": "mcp",
        "caller": caller or "unknown",
        "principal": principal,
        "helper": helper,
        "outcome": outcome,
    }
    logger.info(json.dumps(record, sort_keys=True))


async def run_helper(
    arguments: Mapping[str, Any], *, principal: str, service: Any, caller: str = ""
) -> dict[str, Any]:
    name = arguments.get("helper")
    if not isinstance(name, str) or name not in HELPERS:
        return _invalid("unknown helper")
    dry_run = arguments.get("dry_run", True)
    fields = arguments.get("arguments", {})
    if not isinstance(dry_run, bool) or not isinstance(fields, dict):
        return _invalid("dry_run must be a boolean and arguments an object")
    if DENIED_FIELDS & fields.keys():
        return _invalid("callback targets cannot be set through MCP")

    helper = HELPERS[name]
    try:
        request = json_format.ParseDict(fields, helper.request())
    except (json_format.ParseError, TypeError, ValueError) as error:
        # The parser message repeats caller-supplied names and values.
        return {
            **_invalid("arguments do not match the helper request"),
            "untrusted": {"error": str(error)},
        }

    call = {"helper": name, "arguments": fields}
    expected = confirm_for(name, fields)
    if dry_run:
        return {
            "status": "dry_run",
            "dry_run": True,
            "cost_class": helper.cost_class,
            "confirm": expected,
            "untrusted": {"call": call},
        }
    if principal == "pat":
        return {
            "status": "refused_token",
            "detail": "personal access tokens cannot run writes; run with dry_run true",
        }
    if arguments.get("confirm") != expected:
        return {
            "status": "refused_confirmation",
            "detail": "confirm must equal the confirm text from a dry_run call",
        }
    try:
        response = await getattr(service, name)(request, None)
    except Exception:
        _log_write(name, principal, caller, "error")
        raise
    _log_write(name, principal, caller, "ok")
    return {
        "status": "ok",
        "cost_class": helper.cost_class,
        "untrusted": {
            "call": call,
            # Default values (queued: false for a deduplicated enqueue) are kept, so the
            # handler's response reaches the caller unchanged.
            "result": json_format.MessageToDict(
                response,
                preserving_proto_field_name=True,
                always_print_fields_with_no_presence=True,
            ),
        },
    }


async def call_tool(
    name: Any,
    arguments: Mapping[str, Any] | None,
    *,
    principal: str,
    app_state: Any,
    queue: Any,
    service: Any,
    caller: str = "",
) -> dict[str, Any]:
    arguments = arguments or {}
    try:
        if name == "list_helpers":
            result = {"status": "ok", **list_helpers(app_state)}
        elif name == "get_health":
            result = {"status": "ok", **await get_health(app_state, queue)}
        elif name == "run_helper":
            result = await run_helper(
                arguments, principal=principal, service=service, caller=caller
            )
        else:
            metrics.record_mcp_tool_call(str(name), "invalid")
            return _invalid("unknown tool")
    except Exception:
        metrics.record_mcp_tool_call(name, "error")
        raise
    metrics.record_mcp_tool_call(name, result["status"])
    return result

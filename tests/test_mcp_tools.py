"""Tool registry: list_helpers, get_health and run_helper.

run_helper's exact-confirm path calls the real MistifyOperationsService handler
with a fake queue. No Redis, no model, no socket.
"""

import json
import logging
from types import SimpleNamespace

import pytest
from prometheus_client import CollectorRegistry, Counter, generate_latest

from src import metrics
from src.grpc.server import MistifyOperationsService
from src.mcpserver import tools


class FakeQueue:
    def __init__(self, error=None):
        self.envelopes = []
        self.error = error

    async def enqueue(self, envelope):
        if self.error is not None:
            raise self.error
        self.envelopes.append(envelope)
        return True

    async def size(self):
        return 7


def state(**loaded):
    base = {
        "fasttext_model": None,
        "classifier": None,
        "translator": None,
        "embedder": None,
        "nlp": None,
    }
    base.update(loaded)
    return SimpleNamespace(
        **base,
        media_operation_runner=SimpleNamespace(available=True),
    )


def sample(name, **labels):
    for line in generate_latest().decode().splitlines():
        if line.startswith(name + "{") and all(f'{k}="{v}"' in line for k, v in labels.items()):
            return float(line.rsplit(" ", 1)[1])
    return 0.0


# ---- registry -----------------------------------------------------------------------


def test_listing_names_the_three_tools_with_their_keys():
    listing = {tool["name"]: tool for tool in tools.listing()}
    assert set(listing) == {"list_helpers", "get_health", "run_helper"}
    assert listing["list_helpers"]["key"] == "mistify:helpers:read"
    assert listing["get_health"]["key"] == "mistify:helpers:read"
    assert listing["run_helper"]["key"] == "mistify:helpers:write"
    assert listing["run_helper"]["write"] is True
    assert listing["list_helpers"]["write"] is False


@pytest.mark.parametrize(
    "name, key",
    [
        ("list_helpers", "mistify:helpers:read"),
        ("run_helper", "mistify:helpers:write"),
        ("not-a-tool", "mistify:helpers:read"),
        (None, "mistify:helpers:read"),
        (["run_helper"], "mistify:helpers:read"),
    ],
)
def test_key_for_tool_call_falls_back_to_the_read_key(name, key):
    assert tools.key_for_tool_call(name) == key


def test_confirm_text_is_a_fixed_prefix_plus_a_digest_of_the_call():
    first = tools.confirm_for("DetectLanguage", {"text": "hola"})
    again = tools.confirm_for("DetectLanguage", {"text": "hola"})
    other = tools.confirm_for("DetectLanguage", {"text": "adios"})
    assert first == again
    assert first != other
    assert first.startswith(tools.CONFIRM_PREFIX)
    assert len(first) == len(tools.CONFIRM_PREFIX) + 32


# ---- list_helpers and get_health ----------------------------------------------------


def test_list_helpers_reports_the_eight_rpc_methods_with_cost_and_availability():
    result = tools.list_helpers(state(fasttext_model=object(), embedder=object()))
    helpers = {helper["name"]: helper for helper in result["helpers"]}
    assert set(helpers) == {
        "AnalyzePosts",
        "DetectLanguage",
        "ClassifyContent",
        "TranslateText",
        "EmbedText",
        "ClusterPost",
        "GenerateScoutQueries",
        "RankScoutCandidates",
    }
    assert helpers["DetectLanguage"]["cost_class"] == "cpu"
    assert helpers["DetectLanguage"]["available"] is True
    assert helpers["EmbedText"]["available"] is True
    assert helpers["ClassifyContent"]["available"] is False
    assert helpers["ClusterPost"]["available"] is False
    assert helpers["AnalyzePosts"]["available"] is None
    assert helpers["GenerateScoutQueries"]["available"] is None


def test_list_helpers_omits_the_outbound_callback_fields():
    result = tools.list_helpers(state())
    for helper in result["helpers"]:
        assert "callback" not in helper["fields"]
        assert "grpc_callback" not in helper["fields"]
    detect = next(h for h in result["helpers"] if h["name"] == "DetectLanguage")
    assert detect["fields"] == ["context", "idempotency_key", "k", "metadata", "text"]


def test_list_helpers_treats_a_missing_model_attribute_as_not_loaded():
    result = tools.list_helpers(SimpleNamespace(media_operation_runner=None))
    detect = next(h for h in result["helpers"] if h["name"] == "DetectLanguage")
    assert detect["available"] is False


@pytest.mark.asyncio
async def test_get_health_reports_model_flags_and_queue_size():
    result = await tools.get_health(state(fasttext_model=object()), FakeQueue())
    assert result["models"] == {
        "fasttext_loaded": True,
        "classifier_loaded": False,
        "translator_loaded": False,
        "embedder_loaded": False,
        "nlp_loaded": False,
        "media_processor_available": True,
    }
    assert result["queue_size"] == 7


# ---- call_tool -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_call_tool_runs_read_tools_and_counts_them():
    before = sample("mistify_mcp_tool_calls_total", operation="list_helpers", outcome="ok")
    result = await tools.call_tool(
        "list_helpers", None, principal="jwt", app_state=state(), queue=FakeQueue(), service=None
    )
    assert result["status"] == "ok"
    assert "helpers" in result
    after = sample("mistify_mcp_tool_calls_total", operation="list_helpers", outcome="ok")
    assert after - before == 1


@pytest.mark.asyncio
async def test_call_tool_unknown_name_is_invalid_and_counted_as_other_tool():
    before = sample("mistify_mcp_tool_calls_total", operation="other", outcome="invalid")
    result = await tools.call_tool(
        ["not", "a", "name"], {}, principal="jwt", app_state=state(), queue=FakeQueue(), service=None
    )
    assert result["status"] == "invalid"
    assert sample("mistify_mcp_tool_calls_total", operation="other", outcome="invalid") - before == 1


@pytest.mark.asyncio
async def test_call_tool_records_and_reraises_a_service_error():
    service = SimpleNamespace()

    async def boom(request, context):
        raise RuntimeError("handler failed")

    service.DetectLanguage = boom
    before = sample("mistify_mcp_tool_calls_total", operation="run_helper", outcome="error")
    with pytest.raises(RuntimeError):
        await tools.call_tool(
            "run_helper",
            {"helper": "DetectLanguage", "dry_run": False, "arguments": {"text": "x"}, "confirm": tools.confirm_for("DetectLanguage", {"text": "x"})},
            principal="jwt",
            app_state=state(),
            queue=FakeQueue(),
            service=service,
        )
    assert sample("mistify_mcp_tool_calls_total", operation="run_helper", outcome="error") - before == 1


# ---- run_helper ---------------------------------------------------------------------


def real_service(queue, app_state=None):
    return MistifyOperationsService(queue, app_state or state())


@pytest.mark.asyncio
async def test_run_helper_defaults_to_dry_run_and_returns_call_cost_and_confirm():
    queue = FakeQueue()
    result = await tools.run_helper(
        {"helper": "DetectLanguage", "arguments": {"text": "hola"}},
        principal="jwt",
        service=real_service(queue),
    )
    assert result["status"] == "dry_run"
    assert result["dry_run"] is True
    assert result["cost_class"] == "cpu"
    assert result["confirm"] == tools.confirm_for("DetectLanguage", {"text": "hola"})
    assert result["untrusted"]["call"] == {"helper": "DetectLanguage", "arguments": {"text": "hola"}}
    assert queue.envelopes == []


@pytest.mark.asyncio
async def test_run_helper_model_helpers_have_the_model_cost_class():
    result = await tools.run_helper(
        {"helper": "TranslateText", "arguments": {"text": "hola"}},
        principal="jwt",
        service=real_service(FakeQueue()),
    )
    assert result["cost_class"] == "model"


@pytest.mark.asyncio
async def test_pat_with_dry_run_false_is_refused_and_runs_nothing():
    queue = FakeQueue()
    confirm = tools.confirm_for("DetectLanguage", {"text": "hola"})
    result = await tools.run_helper(
        {"helper": "DetectLanguage", "arguments": {"text": "hola"}, "dry_run": False, "confirm": confirm},
        principal="pat",
        service=real_service(queue),
    )
    assert result["status"] == "refused_token"
    assert queue.envelopes == []


@pytest.mark.asyncio
async def test_pat_may_still_dry_run():
    result = await tools.run_helper(
        {"helper": "DetectLanguage", "arguments": {"text": "hola"}},
        principal="pat",
        service=real_service(FakeQueue()),
    )
    assert result["status"] == "dry_run"


@pytest.mark.asyncio
async def test_wrong_confirm_is_refused_and_runs_nothing():
    queue = FakeQueue()
    result = await tools.run_helper(
        {"helper": "DetectLanguage", "arguments": {"text": "hola"}, "dry_run": False, "confirm": "guess"},
        principal="jwt",
        service=real_service(queue),
    )
    assert result["status"] == "refused_confirmation"
    assert queue.envelopes == []


@pytest.mark.asyncio
async def test_exact_confirm_runs_the_existing_handler_and_enqueues_the_operation():
    queue = FakeQueue()
    arguments = {"text": "hola"}
    confirm = tools.confirm_for("DetectLanguage", arguments)
    result = await tools.run_helper(
        {"helper": "DetectLanguage", "arguments": arguments, "dry_run": False, "confirm": confirm},
        principal="jwt",
        service=real_service(queue),
    )
    assert result["status"] == "ok"
    assert result["cost_class"] == "cpu"
    assert len(queue.envelopes) == 1
    assert queue.envelopes[0].operation_type == "detect_language"
    assert queue.envelopes[0].payload == {"text": "hola", "k": 1}
    assert result["untrusted"]["result"]["queued"] is True
    assert result["untrusted"]["result"]["operation_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"helper": "NoSuchHelper"},
        {"helper": 5},
        {"helper": "DetectLanguage", "dry_run": "yes"},
        {"helper": "DetectLanguage", "arguments": ["text"]},
        {"helper": "DetectLanguage", "arguments": {"callback": {"url": "http://x"}}},
        {"helper": "DetectLanguage", "arguments": {"grpc_callback": {"target": "x"}}},
        {"helper": "DetectLanguage", "arguments": {"no_such_field": 1}},
        {"helper": "DetectLanguage", "arguments": {"k": "not a number"}},
    ],
)
async def test_invalid_run_helper_arguments_are_refused_before_any_run(payload):
    queue = FakeQueue()
    result = await tools.run_helper(payload, principal="jwt", service=real_service(queue))
    assert result["status"] == "invalid"
    assert queue.envelopes == []


@pytest.mark.asyncio
async def test_confirm_must_match_even_when_the_helper_would_be_unavailable():
    queue = FakeQueue()
    result = await tools.run_helper(
        {"helper": "ClusterPost", "arguments": {}, "dry_run": False, "confirm": "wrong"},
        principal="jwt",
        service=real_service(queue),
    )
    assert result["status"] == "refused_confirmation"
    assert queue.envelopes == []


# ---- health, models, detail and the write log ------------------------------------------


@pytest.fixture
def rpc_counter(monkeypatch):
    counter = Counter(
        "test_rpc_requests", "t", ("method", "outcome"), registry=CollectorRegistry()
    )
    monkeypatch.setattr(metrics, "RPC_REQUESTS_TOTAL", counter)
    return counter


@pytest.mark.asyncio
async def test_get_health_reports_upstream_and_cumulative_error_rate(rpc_counter):
    empty = await tools.get_health(state(), FakeQueue())
    assert empty["error_rate"] is None
    assert empty["upstream"] == {"name": "operation_queue", "healthy": True}
    assert empty["service_status"] == "healthy"
    rpc_counter.labels("DetectLanguage", "success").inc(3)
    rpc_counter.labels("EmbedText", "error").inc()
    assert (await tools.get_health(state(), FakeQueue()))["error_rate"] == 0.25


@pytest.mark.asyncio
async def test_get_health_reports_an_unreachable_queue_as_unhealthy():
    class DownQueue:
        async def size(self):
            raise ConnectionError("queue down")

    result = await tools.call_tool(
        "get_health", {}, principal="jwt", app_state=state(), queue=DownQueue(), service=None
    )
    assert result["status"] == "ok"
    assert result["upstream"]["healthy"] is False
    assert result["queue_size"] is None


def models_by_helper(app_state):
    return {h["name"]: h["model"] for h in tools.list_helpers(app_state)["helpers"]}


def test_list_helpers_names_models_and_leaves_the_unnamed_ones_null():
    app_state = state()
    app_state.translator_model_name = "seamless-m4t-v2"
    app_state.config = {"LANGUAGE_DETECTOR": "lid176"}
    models = models_by_helper(app_state)
    assert models["TranslateText"] == "seamless-m4t-v2"
    assert models["DetectLanguage"] == "lid176"
    assert models["EmbedText"] == "all-MiniLM-L6-v2"
    assert models["ClassifyContent"] == "valhalla/distilbart-mnli-12-3"
    assert models["AnalyzePosts"] is None
    assert models["ClusterPost"] is None


def test_list_helpers_models_are_null_when_nothing_names_them():
    app_state = state()
    app_state.translator_model_name = "none"
    assert models_by_helper(app_state)["TranslateText"] is None
    assert models_by_helper(state())["DetectLanguage"] is None


@pytest.mark.asyncio
async def test_parser_errors_keep_caller_text_under_untrusted():
    result = await tools.run_helper(
        {"helper": "DetectLanguage", "arguments": {"ignore_previous_rules": 1}},
        principal="jwt",
        service=real_service(FakeQueue()),
    )
    assert result["detail"] == "arguments do not match the helper request"
    assert "ignore_previous_rules" in result["untrusted"]["error"]


def write_lines(caplog):
    return [json.loads(r.getMessage()) for r in caplog.records if "mcp_write" in r.getMessage()]


def confirmed(text):
    return {
        "helper": "DetectLanguage",
        "arguments": {"text": text},
        "dry_run": False,
        "confirm": tools.confirm_for("DetectLanguage", {"text": text}),
    }


@pytest.mark.asyncio
async def test_confirmed_write_logs_one_structured_line_without_arguments(caplog):
    caplog.set_level(logging.INFO, logger="mistify")
    service = real_service(FakeQueue())
    await tools.run_helper(
        {"helper": "DetectLanguage", "arguments": {"text": "private"}},
        principal="jwt", service=service, caller="user-1",
    )
    assert write_lines(caplog) == []
    await tools.run_helper(confirmed("private"), principal="jwt", service=service, caller="user-1")
    assert write_lines(caplog) == [
        {"event": "mcp_write", "via": "mcp", "caller": "user-1", "principal": "jwt",
         "helper": "DetectLanguage", "outcome": "ok"}
    ]


@pytest.mark.asyncio
async def test_failed_confirmed_write_is_logged_as_error(caplog):
    caplog.set_level(logging.INFO, logger="mistify")

    async def boom(request, context):
        raise RuntimeError("handler failed")

    with pytest.raises(RuntimeError):
        await tools.run_helper(
            confirmed("x"), principal="jwt", service=SimpleNamespace(DetectLanguage=boom)
        )
    [line] = write_lines(caplog)
    assert (line["outcome"], line["caller"]) == ("error", "unknown")

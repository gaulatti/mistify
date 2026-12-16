"""MCP counters: closed label sets, the `other` fallback, parsed from generate_latest."""

import pytest
from prometheus_client import generate_latest

from src import metrics


def series(name):
    """Return {frozenset of label pairs: value} for one metric name from the real exposition."""

    found = {}
    for line in generate_latest().decode().splitlines():
        if not line.startswith(name + "{"):
            continue
        labels_text, value = line[len(name) + 1 :].rsplit("} ", 1)
        labels = frozenset(
            tuple(pair.split("=", 1)[0:1] + [pair.split("=", 1)[1].strip('"')])
            for pair in labels_text.split(",")
        )
        found[labels] = float(value)
    return found


def value(name, **labels):
    return series(name).get(frozenset(labels.items()), 0.0)


def test_all_three_counters_are_in_the_exposition():
    text = generate_latest().decode()
    for name in ("mistify_mcp_tool_calls_total", "mistify_mcp_auth_total", "mistify_mcp_oauth_total"):
        assert f"# TYPE {name} counter" in text


@pytest.mark.parametrize(
    "value_in, allowed, expected",
    [
        ("ok", metrics.MCP_TOOL_OUTCOMES, "ok"),
        ("eyJhbGciOi.fake", metrics.MCP_TOOL_OUTCOMES, "other"),
        ("pmp_pat_" + "A" * 43, metrics.MCP_CREDENTIAL_KINDS, "other"),
    ],
)
def test_mcp_label_bounds_values_to_the_closed_set(value_in, allowed, expected):
    assert metrics.mcp_label(value_in, allowed) == expected


def test_unknown_tool_is_counted_as_other_and_never_by_its_raw_value():
    before = value("mistify_mcp_tool_calls_total", operation="other", outcome="other")
    metrics.record_mcp_tool_call("pmp_pat_" + "B" * 43, "mystery")
    assert value("mistify_mcp_tool_calls_total", operation="other", outcome="other") - before == 1
    for labels in series("mistify_mcp_tool_calls_total"):
        assert not any("pmp_pat_" in part for pair in labels for part in pair)


def test_known_tool_and_outcome_are_counted_under_their_own_labels():
    before = value("mistify_mcp_tool_calls_total", operation="run_helper", outcome="dry_run")
    metrics.record_mcp_tool_call("run_helper", "dry_run")
    assert value("mistify_mcp_tool_calls_total", operation="run_helper", outcome="dry_run") - before == 1


def test_auth_counter_bounds_outcome_and_credential_kind():
    before = value("mistify_mcp_auth_total", outcome="other", method="other")
    metrics.record_mcp_auth("novel", "rejected")
    assert value("mistify_mcp_auth_total", outcome="other", method="other") - before == 1


def test_auth_counter_keeps_known_values():
    before = value("mistify_mcp_auth_total", outcome="rate_limited", method="jwt")
    metrics.record_mcp_auth("rate_limited", "jwt")
    assert value("mistify_mcp_auth_total", outcome="rate_limited", method="jwt") - before == 1


def test_oauth_counter_bounds_step_and_outcome():
    before = value("mistify_mcp_oauth_total", step="other", outcome="other")
    metrics.record_mcp_oauth("unknown-step", "unknown-outcome")
    assert value("mistify_mcp_oauth_total", step="other", outcome="other") - before == 1


def test_oauth_counter_keeps_known_values():
    before = value("mistify_mcp_oauth_total", step="token", outcome="replayed")
    metrics.record_mcp_oauth("token", "replayed")
    assert value("mistify_mcp_oauth_total", step="token", outcome="replayed") - before == 1


def test_closed_label_sets_are_the_documented_ones():
    assert metrics.MCP_TOOL_NAMES == {"list_helpers", "get_health", "run_helper"}
    assert metrics.MCP_CREDENTIAL_KINDS == {"jwt", "pat", "none"}
    assert {"allowed", "missing", "malformed", "denied", "undecided", "unavailable", "rate_limited"} == metrics.MCP_AUTH_OUTCOMES
    assert {"discovery", "register", "authorize", "consent", "callback", "token"} == metrics.MCP_OAUTH_STEPS
    assert {"ok", "rejected", "replayed", "expired", "unavailable", "unconfigured", "full"} == metrics.MCP_OAUTH_OUTCOMES


def test_mcp_counter_label_keys_are_in_the_bounded_key_set():
    # Regression: MCP counters once used `tool` and `credential` label keys, which
    # the bounded-label check in test_metrics_observability.py rejects. Keys must
    # come from the same allowed set; values stay in the closed sets above.
    allowed_label_keys = {
        "channel", "device", "endpoint", "failure_type", "le", "method", "model",
        "operation", "outcome", "phase", "quantile", "reason", "route", "service",
        "status_code", "step", "version",
    }
    assert set(metrics.MCP_TOOL_CALLS_TOTAL._labelnames) <= allowed_label_keys
    assert set(metrics.MCP_AUTH_TOTAL._labelnames) <= allowed_label_keys
    assert set(metrics.MCP_OAUTH_TOTAL._labelnames) <= allowed_label_keys
    assert metrics.MCP_TOOL_CALLS_TOTAL._labelnames == ("operation", "outcome")
    assert metrics.MCP_AUTH_TOTAL._labelnames == ("outcome", "method")

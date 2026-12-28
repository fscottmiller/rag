import os
import runpy
import subprocess  # noqa: S404
import sys
from configparser import ConfigParser
from types import ModuleType
from unittest.mock import Mock

import pytest
from mcp.server.fastmcp import FastMCP

from ultralight_rag import apm, combined


@pytest.mark.parametrize("license_key", [None, "", "  "])
def test_apm_disabled_without_license_key(monkeypatch, license_key):
    if license_key is None:
        monkeypatch.delenv("NEW_RELIC_LICENSE_KEY", raising=False)
    else:
        monkeypatch.setenv("NEW_RELIC_LICENSE_KEY", license_key)

    monkeypatch.setitem(sys.modules, "newrelic", None)
    monkeypatch.setattr(combined, "_default_app", None)

    assert combined.app is combined.get_app()


@pytest.fixture
def agent(monkeypatch):
    package = ModuleType("newrelic")
    package.agent = ModuleType("newrelic.agent")
    package.agent.global_settings = Mock()
    package.agent.initialize = Mock()
    monkeypatch.setitem(sys.modules, "newrelic", package)
    monkeypatch.setitem(sys.modules, "newrelic.agent", package.agent)
    monkeypatch.setenv("NEW_RELIC_LICENSE_KEY", "test-key")
    monkeypatch.setattr(combined, "_default_app", None)
    return package.agent


@pytest.mark.parametrize("app_name", [None, "homelab-rag"])
def test_apm_initializes_with_low_volume_settings(monkeypatch, agent, app_name):
    monkeypatch.setenv("NEW_RELIC_APP_NAME", app_name or "")
    if app_name is None:
        monkeypatch.delenv("NEW_RELIC_APP_NAME")

    assert combined.app is combined.get_app()
    agent.initialize.assert_called_once()
    assert agent.initialize.call_args.kwargs == {"environment": "", "ignore_errors": False}
    assert os.environ["NEW_RELIC_APP_NAME"] == (app_name or "rag")

    config = ConfigParser()
    config.read(agent.initialize.call_args.args[0])
    settings = config["newrelic"]
    assert not settings.getboolean("application_logging.forwarding.enabled")
    assert settings["infinite_tracing.trace_observer_host"] == ""
    assert settings.getboolean("distributed_tracing.enabled")
    assert settings.getint("transaction_events.max_samples_stored") == 200
    assert settings.getint("span_events.max_samples_stored") == 200
    assert settings.getint("custom_insights_events.max_samples_stored") == 100
    assert settings["transaction_tracer.record_sql"] == "obfuscated"
    assert set(settings["attributes.exclude"].split()) >= {
        "request.headers.*",
        "response.headers.*",
        "request.parameters.*",
        "request.body*",
        "request.uri",
    }
    assert not settings.getboolean("error_collector.capture_source")
    assert settings.getboolean("strip_exception_messages.enabled")
    assert not settings.getboolean("ai_monitoring.basic_telemetry.enabled")
    assert not settings.getboolean("ai_monitoring.record_content.enabled")


def test_apm_configuration_error_does_not_cache_an_app(monkeypatch, agent):
    monkeypatch.setenv("NEW_RELIC_APP_NAME", "homelab-rag")
    agent.initialize.side_effect = RuntimeError("invalid agent configuration")

    with pytest.raises(RuntimeError, match="invalid agent configuration"):
        combined.get_app()

    assert combined._default_app is None


@pytest.mark.parametrize("transport", ["stdio", "streamable-http"])
def test_standalone_mcp_initializes_apm_only_for_http(monkeypatch, transport):
    initialize = Mock()
    run = Mock()
    monkeypatch.setenv("MCP_TRANSPORT", transport)
    monkeypatch.setattr(apm, "initialize_apm", initialize)
    monkeypatch.setattr(FastMCP, "run", run)
    module_name = "ultralight_rag.mcp_server.server"
    monkeypatch.delitem(sys.modules, module_name)

    runpy.run_module(module_name, run_name="__main__", alter_sys=True)

    run.assert_called_once_with(transport=transport)
    if transport == "streamable-http":
        initialize.assert_called_once_with()
    else:
        initialize.assert_not_called()


# The real agent patches libraries for the life of the interpreter.
RECORD_REQUEST = """
import sqlite3
from unittest.mock import patch

from fastapi.testclient import TestClient
from newrelic import agent
from newrelic.api.database_trace import DatabaseTrace
from newrelic.core.attribute_filter import DST_ALL
from newrelic.core.config import finalize_application_settings
from newrelic.core.database_utils import SQLConnections
from newrelic.core.stats_engine import StatsEngine


def server_settings(_):
    return finalize_application_settings({
        "agent_config": {
            "application_logging.enabled": True,
            "application_logging.forwarding.enabled": True,
            "infinite_tracing.trace_observer_host": "collector.invalid",
            "transaction_tracer.record_sql": "raw",
            "slow_sql.enabled": True,
            "attributes.exclude": [],
            "span_events.attributes.include": ["request.headers.authorization"],
            "strip_exception_messages.enabled": False,
            "strip_exception_messages.allowlist": ["builtins.ValueError"],
            "error_collector.capture_source": True,
            "browser_monitoring.auto_instrument": True,
            "ai_monitoring.enabled": True,
            "ai_monitoring.basic_telemetry.enabled": True,
            "ai_monitoring.record_content.enabled": True,
        },
        "event_harvest_config": {
            "harvest_limits": {"analytic_event_data": 10000, "custom_event_data": 10000},
        },
        "span_event_harvest_config": {"harvest_limit": 10000},
    })


with patch("newrelic.core.agent.Agent.activate_application"), \
        patch("newrelic.core.agent.Agent.compute_sampled", return_value=False), \
        patch("newrelic.core.agent.Agent.application_settings", side_effect=server_settings), \
        patch("newrelic.core.agent.Agent.record_transaction") as record:
    from ultralight_rag.combined import app

    local = agent.global_settings()
    assert local.license_key == "test-key"
    assert local.app_name == "test-rag"

    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/documents?secret=hidden").json() == []
    assert record.call_count == 1
    assert "list_documents" in record.call_args.args[1].path

    local.transaction_tracer.explain_threshold = 0.0
    local.transaction_tracer.transaction_threshold = 0.0
    with agent.WebTransaction(
        agent.application(), "delete_document", request_path="/documents/private-id"
    ):
        with DatabaseTrace("DELETE FROM documents WHERE id = ?", sqlite3):
            pass
    deletion = record.call_args.args[1]

settings = server_settings(None)
assert not settings.application_logging.enabled
assert not settings.application_logging.forwarding.enabled
assert not settings.infinite_tracing.trace_observer_host
assert not settings.browser_monitoring.auto_instrument
assert not settings.ai_monitoring.enabled
assert not settings.ai_monitoring.basic_telemetry.enabled
assert not settings.ai_monitoring.record_content.enabled
limits = settings.event_harvest_config.harvest_limits
assert limits.analytic_event_data == 200
assert limits.span_event_data == 200
assert limits.custom_event_data == 100
assert settings.transaction_tracer.record_sql == "obfuscated"
assert settings.strip_exception_messages.enabled
assert not settings.strip_exception_messages.allowlist
assert not settings.error_collector.capture_source
for attribute in (
    "request.headers.authorization", "request.headers.cookie", "request.parameters.secret",
    "request.body", "request.uri", "response.headers.set-cookie", "http.url",
):
    assert settings.attribute_filter.apply(attribute, DST_ALL) == 0, attribute

harvest = StatsEngine()
harvest.reset_stats(settings)
harvest.record_transaction(deletion)
connections = SQLConnections()
assert deletion.slow_sql and deletion.request_uri == "/documents/private-id"
assert harvest.slow_sql_data(connections) == []
traces = harvest.transaction_trace_data(connections)
assert traces and all(trace[3] is None for trace in traces)
"""


def test_apm_records_requests_without_reenabling_sensitive_telemetry():
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("NEW_RELIC_", "RAG_"))
    }
    env.update(
        NEW_RELIC_LICENSE_KEY=" test-key ",
        NEW_RELIC_APP_NAME=" test-rag ",
        RAG_EMBEDDING_PROVIDER="ollama",
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", RECORD_REQUEST],
        capture_output=True,
        env=env,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr

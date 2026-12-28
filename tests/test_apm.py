import os
import runpy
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

"""Opt-in New Relic startup for the HTTP entry points."""

import os
from pathlib import Path


def initialize_apm() -> None:
    license_key = os.getenv("NEW_RELIC_LICENSE_KEY", "").strip()
    if not license_key:
        return

    if not os.getenv("NEW_RELIC_APP_NAME", "").strip():
        os.environ["NEW_RELIC_APP_NAME"] = "rag"

    import newrelic.agent

    settings = newrelic.agent.global_settings()
    settings.license_key = license_key
    settings.app_name = os.environ["NEW_RELIC_APP_NAME"].strip()
    settings.ai_monitoring.enabled = None
    # Apply these settings again after the agent merges the collector configuration.
    settings.debug.local_settings_overrides = (
        "application_logging.enabled",
        "application_logging.forwarding.enabled",
        "infinite_tracing.trace_observer_host",
        "event_harvest_config.harvest_limits.analytic_event_data",
        "event_harvest_config.harvest_limits.span_event_data",
        "event_harvest_config.harvest_limits.custom_event_data",
        "transaction_tracer.record_sql",
        "slow_sql.enabled",
        "attributes.exclude",
        "attributes.include",
        "transaction_events.attributes.include",
        "transaction_tracer.attributes.include",
        "transaction_segments.attributes.include",
        "error_collector.attributes.include",
        "span_events.attributes.include",
        "error_collector.capture_source",
        "strip_exception_messages.enabled",
        "strip_exception_messages.allowlist",
        "browser_monitoring.auto_instrument",
        "ai_monitoring.enabled",
        "ai_monitoring.basic_telemetry.enabled",
        "ai_monitoring.record_content.enabled",
    )
    newrelic.agent.initialize(
        Path(__file__).with_name("newrelic.ini"), environment="", ignore_errors=False
    )

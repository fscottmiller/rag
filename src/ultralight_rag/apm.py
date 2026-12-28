"""Opt-in New Relic startup for the HTTP entry points."""

import os
from pathlib import Path


def initialize_apm() -> None:
    if not os.getenv("NEW_RELIC_LICENSE_KEY", "").strip():
        return

    if not os.getenv("NEW_RELIC_APP_NAME", "").strip():
        os.environ["NEW_RELIC_APP_NAME"] = "rag"

    import newrelic.agent

    newrelic.agent.initialize(
        Path(__file__).with_name("newrelic.ini"), environment="", ignore_errors=False
    )

"""Shared test configuration.

Production defaults keep the BlackBerry terminal and legacy routes off and rate
limit compute routes. The suite exercises those surfaces directly, so enable
them here before any test module imports the app. Tests that check the
production defaults override these with ``monkeypatch``.
"""

import os

import pytest

os.environ.setdefault("BB_TERMINAL_ENABLED", "true")
os.environ.setdefault("LEGACY_ROUTES_ENABLED", "true")
os.environ.setdefault("RATE_LIMIT_PER_MINUTE", "0")


@pytest.fixture(autouse=True)
def _reset_request_protection():
    from app.middleware import rate_limiter

    rate_limiter.reset()
    yield
    rate_limiter.reset()

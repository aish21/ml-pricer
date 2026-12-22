"""Shared test configuration.

Production rate-limits the compute routes. The suite calls them directly, so
switch the limit off before any test module imports the app. Tests that check
the production default override it with ``monkeypatch``.
"""

import os

import pytest

os.environ.setdefault("RATE_LIMIT_PER_MINUTE", "0")


@pytest.fixture(autouse=True)
def _reset_request_protection():
    from app.middleware import rate_limiter

    rate_limiter.reset()
    yield
    rate_limiter.reset()

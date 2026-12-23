"""Dropped connections, against a real server.

FastAPI's test client never drops a connection, so these run uvicorn. They
check what happened to the work, not how fast, so a slow runner cannot fail
them.
"""

import http.client
import json
import threading
import time
from contextlib import contextmanager

import httpx
import pytest
import uvicorn

from app.backend import create_app
from app.compute import compute_limiter
from app.services import pricing_service
from src.final.fast_engine import PricingCancelledError, price_phoenix_fast
from unittests.helpers import PRICE_REQUEST

PRICE_PATH = "/api/v2/phoenix/price"
WAIT_S = 30.0

# Runs until its two-second deadline unless something stops it.
LONG_REQUEST = {
    "market": PRICE_REQUEST["market"],
    "contract": PRICE_REQUEST["contract"],
    "accuracy": {"half_width": 0.0002, "deadline_ms": 2000},
}


@pytest.fixture
def port(monkeypatch):
    """The app behind uvicorn on a free port, with one compute slot."""
    monkeypatch.setenv("MAX_CONCURRENT_COMPUTE", "1")
    instance = uvicorn.Server(
        uvicorn.Config(
            create_app(), host="127.0.0.1", port=0, log_config=None, ws="none"
        )
    )
    thread = threading.Thread(target=instance.run, daemon=True)
    thread.start()
    wait_until(lambda: instance.started)
    yield instance.servers[0].sockets[0].getsockname()[1]
    instance.should_exit = True
    thread.join(WAIT_S)
    assert not thread.is_alive()


@pytest.fixture
def engine_outcomes(monkeypatch):
    """What each fast-engine run did: the exception it raised, or None."""
    outcomes = []

    def spy(*args, **kwargs):
        try:
            result = price_phoenix_fast(*args, **kwargs)
        except Exception as error:
            outcomes.append(type(error))
            raise
        outcomes.append(None)
        return result

    monkeypatch.setattr(pricing_service, "price_phoenix_fast", spy)
    return outcomes


def wait_until(condition) -> None:
    give_up = time.monotonic() + WAIT_S
    while not condition():
        assert time.monotonic() < give_up, "condition not met in time"
        time.sleep(0.01)


def in_flight() -> int:
    return compute_limiter.snapshot()["in_flight"]


@contextmanager
def open_request(port: int):
    """Send the long request, and drop the connection on leaving."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=WAIT_S)
    connection.request(
        "POST",
        PRICE_PATH,
        body=json.dumps(LONG_REQUEST),
        headers={"Content-Type": "application/json"},
    )
    try:
        yield
    finally:
        connection.close()


def test_a_dropped_connection_stops_the_run_and_frees_its_slot(port, engine_outcomes):
    before = compute_limiter.snapshot()["abandoned"]

    with open_request(port):
        wait_until(lambda: in_flight() == 1)
    wait_until(lambda: in_flight() == 0)

    assert engine_outcomes == [PricingCancelledError]
    wait_until(lambda: compute_limiter.snapshot()["abandoned"] == before + 1)


def test_a_burst_of_dropped_requests_leaves_the_server_usable(port):
    before = compute_limiter.snapshot()["abandoned"]

    with open_request(port):
        wait_until(lambda: in_flight() == 1)
        for _ in range(9):
            with open_request(port):
                pass

    url = f"http://127.0.0.1:{port}{PRICE_PATH}"
    assert httpx.post(url, json=PRICE_REQUEST, timeout=WAIT_S).status_code == 200
    wait_until(lambda: in_flight() == 0)
    assert compute_limiter.snapshot()["abandoned"] > before

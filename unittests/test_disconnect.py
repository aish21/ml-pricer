"""Dropped connections, against a real server.

FastAPI's test client never drops a connection, so these run uvicorn.
"""

import threading
import time

import httpx
import pytest
import uvicorn

from app.backend import create_app
from unittests.helpers import PRICE_REQUEST

PRICE_PATH = "/api/v2/phoenix/price"
WAIT_S = 5.0


def accuracy_request(half_width: float, deadline_ms: int = 2000) -> dict:
    return {
        "market": PRICE_REQUEST["market"],
        "contract": PRICE_REQUEST["contract"],
        "accuracy": {"half_width": half_width, "deadline_ms": deadline_ms},
    }


# Runs until its two-second deadline unless something stops it.
LONG_REQUEST = accuracy_request(0.0002)


@pytest.fixture
def server(monkeypatch):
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
    port = instance.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    instance.should_exit = True
    thread.join(WAIT_S)
    assert not thread.is_alive()


def wait_until(condition) -> None:
    give_up = time.monotonic() + WAIT_S
    while not condition():
        assert time.monotonic() < give_up, "condition not met in time"
        time.sleep(0.01)


def compute_metrics(server: str) -> dict:
    return httpx.get(f"{server}/health/metrics").json()["protection"]["compute"]


def drop_after(server: str, seconds: float) -> None:
    with pytest.raises(httpx.ReadTimeout):
        httpx.post(
            server + PRICE_PATH,
            json=LONG_REQUEST,
            timeout=httpx.Timeout(WAIT_S, read=seconds),
        )


def test_a_dropped_connection_stops_the_run_and_frees_its_slot(server):
    before = compute_metrics(server)["abandoned"]

    drop_after(server, 0.2)
    dropped = time.monotonic()
    wait_until(lambda: compute_metrics(server)["in_flight"] == 0)

    assert time.monotonic() - dropped < 0.5
    assert compute_metrics(server)["abandoned"] == before + 1


def test_a_burst_of_dropped_requests_leaves_the_server_usable(server):
    before = compute_metrics(server)["abandoned"]
    callers = [
        threading.Thread(target=drop_after, args=(server, 0.3)) for _ in range(10)
    ]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join(WAIT_S)

    response = httpx.post(
        server + PRICE_PATH, json=accuracy_request(0.005), timeout=WAIT_S
    )

    assert response.status_code == 200
    assert response.json()["result"]["accuracy"]["target_met"] is True
    wait_until(lambda: compute_metrics(server)["in_flight"] == 0)
    wait_until(lambda: compute_metrics(server)["abandoned"] == before + 10)

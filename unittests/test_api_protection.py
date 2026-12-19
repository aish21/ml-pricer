import asyncio
import csv
import sqlite3
import time

import pytest
from fastapi.testclient import TestClient

from app.api.legacy import HistoryValidationError, append_history
from app.backend import app
from app.middleware import (
    ComputeLimiter,
    FixedWindowRateLimiter,
    compute_limiter,
    is_compute_request,
)
from app.services.run_store import list_recent_runs, save_run

client = TestClient(app)

PRICE_REQUEST = {
    "payoff_type": "phoenix",
    "params": {
        "S0": 100.0,
        "r": 0.03,
        "sigma": 0.2,
        "T": 1.0,
        "autocall_barrier_frac": 1.05,
        "coupon_barrier_frac": 1.0,
        "coupon_rate": 0.02,
        "knock_in_frac": 0.7,
        "obs_count": 6,
    },
    "n_paths": 20,
}


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/bb"),
        ("GET", "/bb/price"),
        ("GET", "/api/bb/ping"),
        ("GET", "/api/bb/model-status"),
    ],
)
def test_terminal_is_hidden_unless_enabled(monkeypatch, method, path):
    monkeypatch.delenv("BB_TERMINAL_ENABLED", raising=False)

    assert client.request(method, path).status_code == 404

    monkeypatch.setenv("BB_TERMINAL_ENABLED", "true")
    assert client.request(method, path).status_code == 200


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("POST", "/price/", PRICE_REQUEST),
        ("POST", "/api/v1/price", PRICE_REQUEST),
        ("GET", "/history", None),
        ("POST", "/history/append", {"payoff_type": "phoenix"}),
        ("GET", "/training/phoenix", None),
        ("GET", "/payoff_explanation/phoenix", None),
    ],
)
def test_legacy_routes_are_hidden_unless_enabled(monkeypatch, method, path, body):
    monkeypatch.delenv("LEGACY_ROUTES_ENABLED", raising=False)

    response = client.request(method, path, json=body)

    assert response.status_code == 404


def test_current_routes_do_not_depend_on_legacy_flags(monkeypatch):
    monkeypatch.delenv("LEGACY_ROUTES_ENABLED", raising=False)
    monkeypatch.delenv("BB_TERMINAL_ENABLED", raising=False)

    assert client.get("/api/v1/products").status_code == 200
    assert client.get("/health/live").status_code == 200


def test_compute_routes_are_rate_limited_per_client(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")

    statuses = [
        client.post("/api/v1/price", json=PRICE_REQUEST).status_code for _ in range(3)
    ]

    assert statuses[:2] == [200, 200]
    assert statuses[2] == 429
    limited = client.post("/api/v1/price", json=PRICE_REQUEST)
    assert int(limited.headers["Retry-After"]) >= 1
    # Read-only routes are not counted against the compute budget.
    assert client.get("/api/v1/products").status_code == 200


def test_rate_limiter_window_resets_and_bounds_memory():
    limiter = FixedWindowRateLimiter(window_seconds=10.0, max_clients=2)

    assert limiter.check("a", 1, now=0.0) == (True, 0.0)
    allowed, retry_after = limiter.check("a", 1, now=4.0)
    assert allowed is False
    assert retry_after == pytest.approx(6.0)
    assert limiter.check("a", 1, now=10.0)[0] is True
    limiter.check("b", 1, now=10.0)
    limiter.check("c", 1, now=10.0)
    assert len(limiter._windows) == 2


def test_compute_limiter_rejects_when_saturated():
    limiter = ComputeLimiter()

    async def scenario():
        assert await limiter.acquire(1, 0.0) is True
        started = time.monotonic()
        assert await limiter.acquire(1, 0.05) is False
        assert time.monotonic() - started >= 0.04
        limiter.release()
        assert await limiter.acquire(1, 0.0) is True
        limiter.release()

    asyncio.run(scenario())
    assert limiter.snapshot()["in_flight"] == 0


def test_saturated_compute_capacity_returns_503(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_COMPUTE", "1")
    monkeypatch.setenv("COMPUTE_QUEUE_TIMEOUT_S", "0")
    asyncio.run(compute_limiter.acquire(1, 0.0))
    try:
        response = client.post("/api/v1/price", json=PRICE_REQUEST)
    finally:
        compute_limiter.release()

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"
    assert client.post("/api/v1/price", json=PRICE_REQUEST).status_code == 200


def test_oversized_request_body_is_rejected(monkeypatch):
    monkeypatch.setenv("MAX_REQUEST_BODY_BYTES", "1024")

    response = client.post(
        "/api/v1/price",
        content=b"x" * 2048,
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 413


def test_request_id_is_propagated_or_generated():
    supplied = client.get("/health/ready", headers={"X-Request-ID": "trace-123"})
    rejected = client.get("/health/ready", headers={"X-Request-ID": "bad id!"})

    assert supplied.headers["X-Request-ID"] == "trace-123"
    assert rejected.headers["X-Request-ID"] != "bad id!"
    assert len(rejected.headers["X-Request-ID"]) == 32


def test_metrics_report_protection_settings():
    protection = client.get("/health/metrics").json()["protection"]

    assert protection["max_concurrent_compute"] >= 1
    assert protection["compute"]["in_flight"] == 0


@pytest.mark.parametrize(
    "method,path,expected",
    [
        ("POST", "/api/v1/products/phoenix/price/term-structure", True),
        ("POST", "/bb/price", True),
        ("POST", "/price/", True),
        ("GET", "/api/v1/market-data/quote", True),
        ("GET", "/api/v1/products", False),
        ("GET", "/health/ready", False),
    ],
)
def test_compute_request_classification(method, path, expected):
    assert is_compute_request(method, path) is expected


def test_history_append_bounds_values_and_writes_one_header(tmp_path):
    history = tmp_path / "history.csv"

    append_history(history, {"payoff_type": "phoenix", "n_paths": 10, "x": "ignored"})
    append_history(history, {"payoff_type": "phoenix"})
    with pytest.raises(HistoryValidationError):
        append_history(history, {"payoff_type": "p" * 65})

    with open(history, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["payoff_type"] for row in rows] == ["phoenix", "phoenix"]
    assert "x" not in rows[0]


def test_history_endpoint_rejects_oversized_values(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_HISTORY_FILE", str(tmp_path / "history.csv"))

    response = client.post("/history/append", json={"payoff_type": "p" * 65})

    assert response.status_code == 422
    assert not (tmp_path / "history.csv").exists()


def test_run_store_keeps_only_the_newest_rows(monkeypatch, tmp_path):
    db_path = tmp_path / "runs.sqlite3"
    monkeypatch.setenv("MODEL_RUN_STORE_MAX_ROWS", "10")

    run_ids = [
        save_run("phoenix", {"index": index}, {"price": index}, db_path=db_path)
        for index in range(13)
    ]

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM pricing_runs").fetchone()[0] == 10
    retained = {run["run_id"] for run in list_recent_runs(limit=20, db_path=db_path)}
    assert set(run_ids[-10:]) == retained


def test_terminal_rejects_oversized_forms():
    response = client.post(
        "/bb/price",
        content=b"product_key=phoenix&" + b"a" * 9_000,
        headers={"content-type": "application/x-www-form-urlencoded"},
    )

    assert response.status_code == 200
    assert "form too large" in response.text

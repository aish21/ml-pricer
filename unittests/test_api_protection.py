import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from app import settings
from app.backend import app, create_app
from app.compute import ComputeLimiter, compute_limiter
from app.middleware import FixedWindowRateLimiter, is_compute_request

client = TestClient(app)

PRICE_PATH = "/api/v2/phoenix/price"
PRICE_REQUEST = {
    "market": {
        "symbol": "SPY",
        "underlier_type": "etf",
        "currency": "USD",
        "valuation_time": "2026-07-13T12:00:00Z",
        "market_data_time": "2026-07-13T11:59:58Z",
        "spot": 100.0,
        "segments": [
            {
                "end_time_years": 1.0,
                "risk_free_rate": 0.03,
                "dividend_yield": 0.0,
                "volatility": 0.2,
            }
        ],
        "calendar": "XNYS",
        "day_count": "ACT/365F",
        "source": "protection-test",
    },
    "contract": {
        "reference_level": 100.0,
        "maturity_years": 1.0,
        "observation_times_years": [0.5, 1.0],
        "autocall_barrier_fracs": [1.05, 1.05],
        "coupon_barrier_frac": 1.0,
        "coupon_rate": 0.02,
        "knock_in_frac": 0.7,
        "prior_knock_in_breached": False,
        "memory_coupon": False,
    },
    "n_paths": 20,
}


def test_compute_routes_are_rate_limited_per_client(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")

    statuses = [
        client.post(PRICE_PATH, json=PRICE_REQUEST).status_code for _ in range(3)
    ]

    assert statuses[:2] == [200, 200]
    assert statuses[2] == 429
    limited = client.post(PRICE_PATH, json=PRICE_REQUEST)
    assert int(limited.headers["Retry-After"]) >= 1
    # Read-only routes are not counted against the compute budget.
    assert client.get("/api/v2/phoenix/shadow/status").status_code == 200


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
        response = client.post(PRICE_PATH, json=PRICE_REQUEST)
        invalid = client.post(PRICE_PATH, json={})
    finally:
        compute_limiter.release()

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"
    # Validation comes first, so a bad request never needs a slot.
    assert invalid.status_code == 422
    assert client.post(PRICE_PATH, json=PRICE_REQUEST).status_code == 200


def test_oversized_request_body_is_rejected(monkeypatch):
    monkeypatch.setenv("MAX_REQUEST_BODY_BYTES", "1024")

    response = client.post(
        PRICE_PATH,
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
        ("POST", "/api/v2/phoenix/price", True),
        ("POST", "/api/v2/market-data/research-term-structure", True),
        ("POST", "/api/v2/phoenix/shadow/replay", True),
        ("GET", "/api/v2/phoenix/shadow/status", False),
        ("POST", "/health/ready", False),
        ("GET", "/health/ready", False),
    ],
)
def test_compute_request_classification(method, path, expected):
    assert is_compute_request(method, path) is expected


def test_cors_allows_only_configured_origins(monkeypatch):
    monkeypatch.setenv(
        "CORS_ALLOWED_ORIGINS", "https://web.example, http://localhost:5173"
    )
    cors_client = TestClient(create_app())

    ok = cors_client.options(
        PRICE_PATH,
        headers={
            "Origin": "https://web.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == "https://web.example"

    bad = cors_client.options(
        PRICE_PATH,
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in bad.headers


def test_cors_is_closed_by_default(monkeypatch):
    monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)
    assert settings.cors_allowed_origins() == []

    closed = TestClient(create_app()).options(
        PRICE_PATH,
        headers={
            "Origin": "https://web.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in closed.headers

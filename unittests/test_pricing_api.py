import asyncio
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient

from src.final.market import EquityMarketSegment, EquityMarketTermStructure
from app.services.market_data_common import MarketDataRateLimitError
from app.services.research_market_data import (
    ResearchMarketBuildResult,
    ResearchMarketUnsupportedError,
)

os.environ.setdefault(
    "MARKET_SNAPSHOT_STORE_FILE",
    str(Path(tempfile.gettempdir()) / "ml_pricer_test_market_snapshots.sqlite3"),
)

from app.api import v2
from app.backend import app
from unittests.helpers import StubRequest


client = TestClient(app)
TEST_CALIBRATION_ID = f"sha256:{'a' * 64}"

MARKET = {
    "schema_version": "equity-market-term-structure-v1",
    "symbol": "SPY",
    "underlier_type": "etf",
    "currency": "USD",
    "valuation_time": "2026-07-13T12:00:00Z",
    "market_data_time": "2026-07-13T11:59:58Z",
    "spot": 620.0,
    "segments": [
        {
            "end_time_years": 0.5,
            "risk_free_rate": 0.035,
            "dividend_yield": 0.012,
            "volatility": 0.18,
        },
        {
            "end_time_years": 1.0,
            "risk_free_rate": 0.04,
            "dividend_yield": 0.013,
            "volatility": 0.21,
        },
    ],
    "calendar": "XNYS",
    "day_count": "ACT/365F",
    "source": "test-term-structure",
}

# A note struck today: reference at spot, six even observations, flat autocall.
NEW_ISSUE_CONTRACT = {
    "contract_version": "phoenix-single-v3",
    "reference_level": 620.0,
    "maturity_years": 1.0,
    "observation_times_years": [index / 6 for index in range(1, 7)],
    "autocall_barrier_fracs": [1.05] * 6,
    "coupon_barrier_frac": 1.0,
    "coupon_rate": 0.02,
    "knock_in_frac": 0.7,
    "prior_knock_in_breached": False,
    "memory_coupon": False,
}

SEASONED_CONTRACT = {
    "contract_version": "phoenix-single-v3",
    "reference_level": 650.0,
    "maturity_years": 1.0,
    "observation_times_years": [0.18, 0.43, 0.68, 1.0],
    "autocall_barrier_fracs": [1.10, 1.05, 1.0, 0.95],
    "coupon_barrier_frac": 0.8,
    "coupon_rate": 0.02,
    "knock_in_frac": 0.6,
    "prior_knock_in_breached": False,
    "memory_coupon": True,
    "unpaid_coupon_count": 2,
}

PRICE_REQUEST = {"market": MARKET, "contract": NEW_ISSUE_CONTRACT, "n_paths": 20}
SEASONED_REQUEST = {**PRICE_REQUEST, "contract": SEASONED_CONTRACT}

SCENARIO_REQUEST = {
    **PRICE_REQUEST,
    "shock": {
        "spot_pct": -10.0,
        "rate_parallel_bps": 25.0,
        "segment_shocks": [{"segment_index": 1, "volatility_abs": 0.02}],
    },
    "seed": 42,
}

RISK_REQUEST = {
    **PRICE_REQUEST,
    "bumps": {
        "spot_relative": 0.01,
        "volatility_absolute": 0.01,
        "rate_bps": 10.0,
        "dividend_bps": 10.0,
    },
    "seed": 42,
}

RESEARCH_BUILD_REQUEST = {
    "market": {"symbol": "SPY", "underlier_type": "etf", "currency": "USD"},
    "maturity_years": 1.0,
}


def _price(payload):
    return client.post("/api/v2/phoenix/price", json=payload)


def make_research_market_result():
    market = EquityMarketTermStructure(
        symbol="SPY",
        underlier_type="etf",
        currency="USD",
        valuation_time=datetime(2026, 7, 13, 12, 0, 2, tzinfo=timezone.utc),
        market_data_time=datetime(2026, 7, 13, 12, 0, tzinfo=timezone.utc),
        spot=620.25,
        segments=(
            EquityMarketSegment(0.5, 0.035, 0.012, 0.18),
            EquityMarketSegment(1.0, 0.04, 0.013, 0.21),
        ),
        calendar="ARCX",
        day_count="ACT/365F",
        source="research-api-test",
    )
    return ResearchMarketBuildResult(
        market=market,
        calibration={
            "calibration_version": "equity-research-market-v1",
            "calibration_id": TEST_CALIBRATION_ID,
            "term_structure_id": market.term_structure_id,
            "research_only": True,
            "methods": {
                "risk_free_rate": "treasury-cmt-continuous-zero-proxy-v1",
                "dividend_yield": "yfinance-trailing-cash-distribution-yield-v1",
                "volatility": "yfinance-atm-forward-variance-v1",
            },
            "warnings": ["test research warning"],
        },
    )


class FakeResearchMarketDataService:
    def __init__(self):
        self.result = make_research_market_result()

    def build_term_structure(self, symbol, underlier_type, maturity_years):
        assert symbol == "SPY"
        assert underlier_type == "etf"
        assert maturity_years == 1.0
        return self.result


def test_pricing_api_returns_versioned_reference_result():
    response = _price({**PRICE_REQUEST, "seed": 7})

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["contract_version"] == "phoenix-single-v3"
    assert result["pricing_method"] == "monte_carlo_reference"
    assert result["model_version"] == "equity-gbm-piecewise-v1"
    assert result["seed"] == 7
    assert len(result["confidence_interval"]) == 2
    assert result["underlier"] == {"symbol": "SPY", "type": "etf", "currency": "USD"}
    assert result["market_term_structure"]["segments"][1]["volatility"] == 0.21


def test_health_endpoints_are_available():
    live = client.get("/health/live")
    ready = client.get("/health/ready")

    assert live.status_code == 200
    assert live.json() == {"status": "alive"}
    assert ready.status_code == 200
    assert ready.headers["X-Request-ID"]
    payload = ready.json()
    assert payload["contract_version"] == "phoenix-single-v3"
    assert payload["contract_versions"] == ["phoenix-single-v3"]
    assert payload["market_model_version"] == "equity-gbm-piecewise-v1"
    assert payload["diagnostics_version"] == "phoenix-reference-diagnostics-v1"
    assert payload["market_snapshot_store"]["available"] is True
    assert payload["operations_monitoring"]["version"] == "operations-monitoring-v1"


def test_readiness_reports_credential_free_research_market_data():
    payload = client.get("/health/ready").json()

    assert payload["market_data"] == {
        "enabled": True,
        "configured": True,
        "provider": "yfinance",
        "credentials_required": False,
        "research_only": True,
    }
    assert payload["research_market"] == {
        "enabled": True,
        "configured": True,
        "calibration_version": "equity-research-market-v1",
        "currency": "USD",
        "underlier_types": ["equity", "etf"],
        "sources": ["U.S. Department of the Treasury", "yfinance"],
        "credentials_required": False,
        "research_only": True,
    }


def test_operations_metrics_expose_process_health_without_request_payloads():
    client.get("/")
    response = client.get("/health/metrics")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["operations"]["version"] == "operations-monitoring-v1"
    assert payload["operations"]["requests"]["total"] >= 1
    assert payload["operations"]["requests"]["server_error_rate"] >= 0.0
    assert payload["market_snapshot_store"]["available"] is True
    assert "X-Request-ID" in response.headers
    assert "payload" not in payload["operations"]


def test_pricing_api_rejects_lookahead_market_data():
    market = {**MARKET, "market_data_time": "2026-07-13T12:00:01Z"}

    response = _price({**PRICE_REQUEST, "market": market})

    assert response.status_code == 422
    assert "cannot be after valuation_time" in response.json()["message"]


def test_pricing_api_rejects_non_equity_like_underlier():
    market = {**MARKET, "underlier_type": "crypto"}

    assert _price({**PRICE_REQUEST, "market": market}).status_code == 422


def test_pricing_api_rejects_unknown_request_fields():
    assert _price({**PRICE_REQUEST, "use_log_target": False}).status_code == 422


def test_pricing_api_rejects_unsorted_or_short_segments():
    unsorted = {**MARKET, "segments": list(reversed(MARKET["segments"]))}
    response = _price({**PRICE_REQUEST, "market": unsorted})
    assert response.status_code == 422
    assert "strictly increasing" in response.json()["message"]

    short = {**MARKET, "segments": MARKET["segments"][:1]}
    response = _price({**PRICE_REQUEST, "market": short})
    assert response.status_code == 422
    assert "does not cover" in response.json()["message"]


def test_pricing_api_rejects_inconsistent_derived_market_metadata():
    priced = _price(PRICE_REQUEST).json()["result"]["market_term_structure"]
    market = {**priced, "term_structure_id": f"sha256:{'0' * 64}"}

    response = _price({**PRICE_REQUEST, "market": market})

    assert response.status_code == 422
    assert "term_structure_id does not match" in response.json()["message"]


def test_seasoned_pricing_preserves_reference_level_and_exact_schedule():
    response = _price(SEASONED_REQUEST)

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["market_term_structure"]["spot"] == 620.0
    assert result["contract"]["reference_level"] == 650.0
    assert result["contract"]["observation_times_years"] == [0.18, 0.43, 0.68, 1.0]
    assert result["contract"]["contract_id"].startswith("sha256:")


def test_pricing_api_prices_memory_and_stepdown_contract_beside_shadow():
    response = _price(SEASONED_REQUEST)

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["contract"]["memory_coupon"] is True
    assert result["contract"]["unpaid_coupon_count"] == 2
    assert result["contract"]["autocall_stepdown"] == pytest.approx(0.15)
    assert result["surrogate_shadow"]["status"] == "disabled"
    assert result["surrogate_shadow"]["mode"] == "shadow-only"
    assert result["surrogate_shadow"]["used_for_price"] is False


def test_pricing_api_rejects_schedule_without_maturity_observation():
    contract = {
        **SEASONED_CONTRACT,
        "observation_times_years": [0.25, 0.75],
        "autocall_barrier_fracs": [1.05, 1.0],
    }

    response = _price({**SEASONED_REQUEST, "contract": contract})

    assert response.status_code == 422
    assert "final observation time" in response.json()["message"]


def test_shadow_status_is_exposed():
    status = client.get("/api/v2/phoenix/shadow/status")

    assert status.status_code == 200
    products = status.json()["runtime"]["products"]
    assert products["phoenix_v3"]["artifact_available"] is True
    assert products["phoenix_v3"]["runtime_approved"] is False


def test_diagnostics_api_returns_bounded_visualization_data():
    payload = {
        **SEASONED_REQUEST,
        "n_paths": 100,
        "seed": 7,
        "convergence_path_counts": [50, 100],
        "spot_shocks_pct": [-10.0, 0.0, 10.0],
        "volatility_shocks_abs": [0.0],
    }

    response = client.post("/api/v2/phoenix/diagnostics", json=payload)

    assert response.status_code == 200
    diagnostics = response.json()["diagnostics"]
    assert diagnostics["contract_version"] == "phoenix-single-v3"
    assert len(diagnostics["surface"]["cells"]) == 3
    assert diagnostics["provenance"]["raw_paths_returned"] is False
    assert diagnostics["provenance"]["contract"]["contract_id"].startswith("sha256:")


def test_research_market_build_returns_a_priceable_calibrated_structure(
    monkeypatch,
):
    monkeypatch.setattr(
        "app.api.v2.get_research_market_data_service",
        FakeResearchMarketDataService,
    )

    response = client.post(
        "/api/v2/market-data/research-term-structure", json=RESEARCH_BUILD_REQUEST
    )

    assert response.status_code == 200
    result = response.json()
    assert result["market_term_structure"]["schema_version"] == (
        "equity-market-term-structure-v1"
    )
    assert result["market_calibration"]["calibration_id"] == TEST_CALIBRATION_ID
    assert result["market_calibration"]["research_only"] is True
    priced = _price(
        {**PRICE_REQUEST, "market": result["market_term_structure"], "n_paths": 100}
    )
    assert priced.status_code == 200
    assert priced.json()["result"]["market_term_structure"]["spot"] == 620.25


def test_research_market_build_rejects_unsupported_calibration(monkeypatch):
    class UnsupportedResearchMarketDataService:
        def build_term_structure(self, **kwargs):
            raise ResearchMarketUnsupportedError(
                "research calibration currently supports USD underliers only"
            )

    monkeypatch.setattr(
        "app.api.v2.get_research_market_data_service",
        UnsupportedResearchMarketDataService,
    )

    response = client.post(
        "/api/v2/market-data/research-term-structure", json=RESEARCH_BUILD_REQUEST
    )

    assert response.status_code == 422
    assert response.json()["message"] == (
        "research calibration currently supports USD underliers only"
    )


def test_market_data_failure_is_sanitized(monkeypatch):
    def rate_limited():
        raise MarketDataRateLimitError("market data provider rate limit reached")

    monkeypatch.setattr("app.api.v2.get_research_market_data_service", rate_limited)

    response = client.post(
        "/api/v2/market-data/research-term-structure", json=RESEARCH_BUILD_REQUEST
    )

    assert response.status_code == 503
    assert response.json() == {
        "status": "error",
        "message": "market data provider rate limit reached",
    }


def test_scenario_api_returns_paired_result_for_the_contract():
    response = client.post("/api/v2/phoenix/scenario", json=SCENARIO_REQUEST)

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["scenario_version"] == "equity-market-scenario-v1"
    assert result["provenance"]["common_random_numbers"] is True
    assert result["contract"]["reference_level"] == 620.0
    assert result["shocked_market"]["spot"] == 558.0
    assert result["shock"]["segment_shocks"][0]["segment_index"] == 1
    assert len(result["pnl"]["confidence_interval"]) == 2


def test_scenario_api_keeps_a_seasoned_contract_fixed():
    payload = {**SCENARIO_REQUEST, "contract": SEASONED_CONTRACT}

    response = client.post("/api/v2/phoenix/scenario", json=payload)

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["contract"]["reference_level"] == 650.0
    assert result["contract"]["unpaid_coupon_count"] == 2
    assert result["provenance"]["contract_id"] == result["contract"]["contract_id"]


def test_risk_api_returns_greeks_and_provenance():
    response = client.post("/api/v2/phoenix/risk", json=RISK_REQUEST)

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["risk_version"] == "equity-risk-analytics-v1"
    assert set(result["sensitivities"]) == {
        "delta",
        "gamma",
        "vega",
        "rho",
        "dividend_rho",
    }
    assert result["provenance"]["model_version"] == "equity-gbm-piecewise-v1"
    assert result["provenance"]["contract_version"] == "phoenix-single-v3"
    assert result["provenance"]["seed"] == 42


def test_scenario_api_rejects_empty_or_invalid_shocks():
    empty = {**SCENARIO_REQUEST, "shock": {}}
    invalid = {
        **SCENARIO_REQUEST,
        "shock": {"segment_shocks": [{"segment_index": 9, "rate_bps": 1}]},
    }

    empty_response = client.post("/api/v2/phoenix/scenario", json=empty)
    invalid_response = client.post("/api/v2/phoenix/scenario", json=invalid)

    assert empty_response.status_code == 422
    assert "at least one" in empty_response.json()["message"]
    assert invalid_response.status_code == 422
    assert "outside" in invalid_response.json()["message"]


def test_openapi_describes_every_field_the_web_app_reads():
    schemas = app.openapi()["components"]["schemas"]

    assert {
        "price",
        "standard_error",
        "confidence_interval",
        "latency_ms",
        "pricing_method",
        "accuracy",
        "contract",
        "market_term_structure",
    } <= set(schemas["PriceResult"]["properties"])
    assert {
        "target_half_width",
        "achieved_half_width",
        "target_met",
        "stopped_by",
        "n_paths",
        "batches",
        "deadline_ms",
        "elapsed_ms",
        "engine_version",
    } <= set(schemas["AccuracyResult"]["properties"])
    assert {"cashflows", "convergence", "surface"} <= set(
        schemas["Diagnostics"]["properties"]
    )
    assert "units" in schemas["Sensitivity"]["properties"]
    assert {"market_term_structure", "market_calibration"} <= set(
        schemas["ResearchMarketEnvelope"]["properties"]
    )


def test_response_models_keep_undeclared_fields():
    result = _price(SEASONED_REQUEST).json()["result"]

    assert "reference" in result
    assert "warnings" in result
    assert "surrogate_shadow" in result
    assert "autocall_stepdown" in result["contract"]
    assert "age_seconds" in result["market_term_structure"]


def test_response_models_drop_nothing_the_services_return(monkeypatch):
    monkeypatch.setattr(
        "app.api.v2.get_research_market_data_service",
        FakeResearchMarketDataService,
    )
    diagnostics_request = {
        **SEASONED_REQUEST,
        "n_paths": 100,
        "convergence_path_counts": [50, 100],
        "spot_shocks_pct": [-10.0, 0.0],
        "volatility_shocks_abs": [0.0],
    }
    adaptive_request = {
        "market": MARKET,
        "contract": SEASONED_CONTRACT,
        "accuracy": {"half_width": 0.02},
    }
    routes = [
        ("/api/v2/phoenix/price", SEASONED_REQUEST, v2.PhoenixPricingRequest),
        ("/api/v2/phoenix/price", adaptive_request, v2.PhoenixPricingRequest),
        (
            "/api/v2/phoenix/diagnostics",
            diagnostics_request,
            v2.PhoenixDiagnosticsRequest,
        ),
        ("/api/v2/phoenix/risk", RISK_REQUEST, v2.PhoenixRiskRequest),
        (
            "/api/v2/market-data/research-term-structure",
            RESEARCH_BUILD_REQUEST,
            v2.ResearchTermStructureBuildRequest,
        ),
    ]

    def key_paths(value, prefix=""):
        if isinstance(value, dict):
            for key, child in value.items():
                yield from key_paths(child, f"{prefix}/{key}")
        elif isinstance(value, list) and value:
            yield from key_paths(value[0], f"{prefix}[]")
        else:
            yield prefix

    async def call(endpoint, body):
        return await endpoint(body, StubRequest())

    for path, payload, request_model in routes:
        route = next(r for r in app.routes if getattr(r, "path", None) == path)
        # The endpoint called directly: what the service built, no response model.
        raw = jsonable_encoder(
            asyncio.run(call(route.endpoint, request_model(**payload)))
        )
        served = client.post(path, json=payload).json()

        assert set(key_paths(served)) == set(key_paths(raw)), path


ACCURACY_REQUEST = {
    "market": MARKET,
    "contract": NEW_ISSUE_CONTRACT,
    "accuracy": {"half_width": 0.005},
}


def test_accuracy_request_returns_an_adaptive_price():
    response = _price(ACCURACY_REQUEST)

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["pricing_method"] == "monte_carlo_adaptive"
    assert result["accuracy"]["deadline_ms"] == 1000
    assert result["accuracy"]["queued_ms"] >= 0
    assert result["accuracy"]["engine_version"] == "phoenix-fast-mc-v1"
    assert result["accuracy"]["target_half_width"] == 0.005
    assert result["n_paths"] == result["accuracy"]["n_paths"]
    assert result["surrogate_shadow"]["status"] == "disabled"
    assert "reference" not in result


def test_price_request_rejects_both_paths_and_accuracy():
    response = _price({**ACCURACY_REQUEST, "n_paths": 100})

    assert response.status_code == 422
    assert "either n_paths or accuracy" in response.text


def test_null_paths_beside_accuracy_is_accepted():
    response = _price({**ACCURACY_REQUEST, "n_paths": None})

    assert response.status_code == 200
    assert response.json()["result"]["pricing_method"] == "monte_carlo_adaptive"


@pytest.mark.parametrize(
    "accuracy",
    [
        {"half_width": 0.0001},
        {"half_width": 0.06},
        {"half_width": 0.005, "deadline_ms": 49},
        {"half_width": 0.005, "deadline_ms": 2001},
    ],
)
def test_accuracy_bounds_are_enforced(accuracy):
    assert _price({**ACCURACY_REQUEST, "accuracy": accuracy}).status_code == 422


def test_price_request_without_paths_or_accuracy_prices_2000_reference_paths():
    payload = {"market": MARKET, "contract": NEW_ISSUE_CONTRACT}
    result = _price(payload).json()["result"]

    assert result["n_paths"] == 2000
    assert result["pricing_method"] == "monte_carlo_reference"
    assert "accuracy" not in result

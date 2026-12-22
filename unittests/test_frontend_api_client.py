import pytest
import requests

from app.ui.api_client import FrontendApiError, MlPricerApi


class FakeResponse:
    def __init__(self, body, *, ok=True, status_code=200):
        self._body = body
        self.ok = ok
        self.status_code = status_code

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        if self.error:
            raise self.error
        return self.response


CONTRACT = {"contract_version": "phoenix-single-v3", "reference_level": 90.0}


def test_api_client_prices_market_and_contract_through_v2():
    session = FakeSession(FakeResponse({"status": "success", "result": {"price": 0.9}}))
    client = MlPricerApi("http://pricing", session=session)

    result = client.price(market={"spot": 90.0}, contract=CONTRACT, n_paths=500, seed=7)

    method, url, kwargs = session.calls[0]
    assert result["price"] == 0.9
    assert (method, url) == ("POST", "http://pricing/api/v2/phoenix/price")
    assert kwargs["json"] == {
        "market": {"spot": 90.0},
        "contract": CONTRACT,
        "n_paths": 500,
        "seed": 7,
    }


def test_api_client_sends_the_contract_to_every_phoenix_operation():
    body = {"status": "success", "result": {}, "diagnostics": {}}
    session = FakeSession(FakeResponse(body))
    client = MlPricerApi("http://pricing", session=session)
    common = {"market": {}, "contract": CONTRACT, "seed": 7}

    client.diagnostics(
        **common,
        n_paths=50_000,
        spot_shocks_pct=[0.0],
        volatility_shocks_abs=[0.0],
    )
    client.scenario(**common, shock={"spot_pct": -10.0}, n_paths=500)
    client.risk(**common, bumps={"spot_relative": 0.01}, n_paths=500)

    urls = [url for _, url, _ in session.calls]
    assert urls == [
        "http://pricing/api/v2/phoenix/diagnostics",
        "http://pricing/api/v2/phoenix/scenario",
        "http://pricing/api/v2/phoenix/risk",
    ]
    assert all(kwargs["json"]["contract"] == CONTRACT for _, _, kwargs in session.calls)
    # Diagnostics are capped client-side to the backend's request limit.
    assert session.calls[0][2]["json"]["n_paths"] == 5_000


def test_api_client_builds_research_markets_through_v2():
    body = {
        "status": "success",
        "market_term_structure": {"spot": 620.0},
        "market_calibration": {"calibration_id": "c"},
        "market_snapshot": {"snapshot_id": "s"},
    }
    session = FakeSession(FakeResponse(body))
    client = MlPricerApi("http://pricing", session=session)

    bundle = client.build_research_market_bundle(
        symbol="SPY", underlier_type="etf", maturity_years=1.0
    )

    assert session.calls[0][1] == (
        "http://pricing/api/v2/market-data/research-term-structure"
    )
    assert bundle == {
        "market": {"spot": 620.0},
        "calibration": {"calibration_id": "c"},
        "snapshot": {"snapshot_id": "s"},
    }


def test_api_client_surfaces_sanitized_backend_message():
    session = FakeSession(
        FakeResponse(
            {"status": "error", "message": "invalid schedule"},
            ok=False,
            status_code=422,
        )
    )
    client = MlPricerApi("http://pricing", session=session)

    with pytest.raises(FrontendApiError, match="invalid schedule"):
        client.build_research_market(
            symbol="SPY",
            underlier_type="etf",
            maturity_years=1.0,
        )


def test_api_client_identifies_the_first_invalid_request_field():
    session = FakeSession(
        FakeResponse(
            {
                "detail": [
                    {
                        "type": "extra_forbidden",
                        "loc": ["body", "market", "unexpected"],
                        "msg": "Extra inputs are not permitted",
                        "input": "sensitive value",
                    }
                ]
            },
            ok=False,
            status_code=422,
        )
    )
    client = MlPricerApi("http://pricing", session=session)

    with pytest.raises(
        FrontendApiError,
        match="market.unexpected.*Extra inputs are not permitted",
    ) as error:
        client.price(market={}, contract=CONTRACT, n_paths=500, seed=42)

    assert "sensitive value" not in str(error.value)


def test_api_client_hides_transport_details():
    session = FakeSession(error=requests.ConnectionError("secret upstream detail"))
    client = MlPricerApi("http://pricing", session=session)

    with pytest.raises(FrontendApiError, match="could not be reached") as error:
        client.price(market={}, contract=CONTRACT, n_paths=500, seed=42)

    assert "secret" not in str(error.value)

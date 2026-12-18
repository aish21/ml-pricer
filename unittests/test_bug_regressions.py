"""Regression tests for defects found in the December 2026 review."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.backend import app
from app.services.pricing_service import (
    InvalidPricingInputError,
    UnsupportedProductError,
    price_product,
)
from src.final.barrier_reverse_convertible import BarrierReverseConvertiblePayoff
from src.final.data_generator import simulate_gbm_paths
from src.final.time_grid import locate_event_indices

client = TestClient(app)

PHOENIX_PARAMS = {
    "S0": 100.0,
    "r": 0.03,
    "sigma": 0.2,
    "T": 1.0,
    "autocall_barrier_frac": 1.05,
    "coupon_barrier_frac": 1.0,
    "coupon_rate": 0.02,
    "knock_in_frac": 0.7,
    "obs_count": 6,
}


def test_flat_route_refuses_products_without_legacy_permission():
    with pytest.raises(UnsupportedProductError, match="term-structure endpoint"):
        price_product(
            "barrier_reverse_convertible",
            {
                "S0": 100.0,
                "r": 0.03,
                "sigma": 0.2,
                "T": 1.0,
                "coupon_rate_per_period": 0.02,
                "strike_frac": 1.0,
                "knock_in_frac": 0.7,
                "obs_count": 4,
            },
            n_paths=20,
        )

    response = client.post(
        "/api/v1/price",
        json={
            "payoff_type": "barrier_reverse_convertible",
            "params": {"S0": 100.0},
            "n_paths": 20,
        },
    )
    assert response.status_code == 400


@pytest.mark.parametrize("bad_value", [2.9, True, "6.5", float("nan")])
def test_integer_parameters_are_not_truncated_or_coerced(bad_value):
    with pytest.raises(InvalidPricingInputError, match="obs_count"):
        price_product("phoenix", {**PHOENIX_PARAMS, "obs_count": bad_value}, 20)


@pytest.mark.parametrize("good_value", [6, 6.0, "6", " 6 "])
def test_integer_parameters_accept_integral_values(good_value):
    result = price_product("phoenix", {**PHOENIX_PARAMS, "obs_count": good_value}, 20)

    assert result["params"]["obs_count"] == 6


def test_float_parameters_reject_booleans():
    with pytest.raises(InvalidPricingInputError, match="sigma"):
        price_product("phoenix", {**PHOENIX_PARAMS, "sigma": True}, 20)


@pytest.mark.parametrize("coupon_count", [1, 4, 5, 7, 12, 252])
def test_flat_reverse_convertible_payoff_supports_every_coupon_count(coupon_count):
    payoff = BarrierReverseConvertiblePayoff()
    params = {
        "S0": 100.0,
        "coupon_rate_per_period": 0.01,
        "strike_frac": 1.0,
        "knock_in_frac": 0.7,
        "obs_count": coupon_count,
    }
    paths = simulate_gbm_paths(100.0, 0.03, 0.2, 1.0, 252, 200, seed=1)

    values = payoff.compute_payoff(paths, params, 0.03, 1.0)

    assert values.shape == (200,)
    assert np.all(np.isfinite(values))


def test_event_lookup_tolerates_rounding_on_either_side_of_a_grid_point():
    grid = np.linspace(0.0, 1.0, 253)
    events = np.array([1.0 / 12.0, grid[21] - 1e-15, grid[21] + 1e-15, 1.0])

    assert locate_event_indices(grid, events) == [21, 21, 21, 252]
    with pytest.raises(ValueError, match="coupon time"):
        locate_event_indices(grid, np.array([0.5 + 1e-3]), label="coupon")


@pytest.mark.parametrize(
    "payoff_type", ["phoenix", "accumulator", "barrier", "decumulator"]
)
def test_payoff_explanations_contain_valid_latex(payoff_type):
    response = client.get(f"/payoff_explanation/{payoff_type}")

    latex = response.json()["explanation"]["latex"]
    assert "\t" not in latex
    assert "\\text{" in latex


@pytest.mark.parametrize(
    "error,status",
    [
        ("unsupported", 400),
        ("invalid", 422),
        ("service", 503),
        ("unexpected", 500),
    ],
)
def test_every_endpoint_shares_one_error_mapping(monkeypatch, error, status):
    """The reverse-convertible endpoint used to return 503 for an unsupported
    product while every other endpoint returned 400."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api import v1
    from app.services.pricing_service import (
        InvalidPricingInputError,
        PricingServiceError,
        UnsupportedProductError,
    )

    errors = {
        "unsupported": UnsupportedProductError("not here"),
        "invalid": InvalidPricingInputError("bad input"),
        "service": PricingServiceError("engine down"),
        "unexpected": RuntimeError("secret internal detail"),
    }

    def failing():
        raise errors[error]

    app = FastAPI()
    app.add_api_route("/probe", v1.api_errors("probe failed")(failing))
    response = TestClient(app).get("/probe")

    assert response.status_code == status
    if error == "unexpected":
        assert response.json()["message"] == "probe failed"
        assert "secret" not in response.text

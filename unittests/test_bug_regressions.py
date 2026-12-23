"""Regression tests for defects found in the December 2026 review."""

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import v2
from app.services.market_data_common import (
    MarketDataNotFoundError,
    MarketDataUpstreamError,
)
from app.services.pricing_service import InvalidPricingInputError, PricingServiceError
from src.final.phoenix_contract import PhoenixContractValidationError
from src.final.time_grid import locate_event_indices


def test_event_lookup_tolerates_rounding_on_either_side_of_a_grid_point():
    grid = np.linspace(0.0, 1.0, 253)
    events = np.array([1.0 / 12.0, grid[21] - 1e-15, grid[21] + 1e-15, 1.0])

    assert locate_event_indices(grid, events) == [21, 21, 21, 252]
    with pytest.raises(ValueError, match="coupon time"):
        locate_event_indices(grid, np.array([0.5 + 1e-3]), label="coupon")


@pytest.mark.parametrize(
    "error,status",
    [
        (InvalidPricingInputError("bad input"), 422),
        (PhoenixContractValidationError("bad contract"), 422),
        (MarketDataNotFoundError("no such symbol"), 404),
        (MarketDataUpstreamError("provider failed"), 502),
        (PricingServiceError("engine down"), 503),
        (RuntimeError("secret internal detail"), 500),
    ],
)
def test_every_endpoint_shares_one_error_mapping(error, status):
    """Endpoints used to map the same domain error to different statuses."""

    async def failing():
        raise error

    probe = FastAPI()
    probe.add_api_route("/probe", v2.api_errors("probe failed")(failing))
    response = TestClient(probe).get("/probe")

    assert response.status_code == status
    if status == 500:
        assert response.json()["message"] == "probe failed"
        assert "secret" not in response.text
    else:
        assert response.json() == {"status": "error", "message": str(error)}

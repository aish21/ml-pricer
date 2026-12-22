from app.frontend_support import (
    compact_nonzero_shock,
)


def test_frontend_compacts_parallel_and_bucket_shocks():
    shock = compact_nonzero_shock(
        spot_pct=-10,
        rate_parallel_bps=0,
        dividend_parallel_bps=5,
        volatility_parallel_abs=0,
        segment_shock={
            "segment_index": 1,
            "rate_bps": 10,
            "dividend_bps": 0,
            "volatility_abs": 0.02,
        },
    )
    assert shock == {
        "spot_pct": -10.0,
        "dividend_parallel_bps": 5.0,
        "segment_shocks": [
            {"segment_index": 1, "rate_bps": 10.0, "volatility_abs": 0.02}
        ],
    }

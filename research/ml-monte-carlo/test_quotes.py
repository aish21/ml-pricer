"""Checks on reading the option quotes for M0. Needs pandas, so run it with the app's
environment:  venv/Scripts/python.exe -m pytest research/ml-monte-carlo/test_quotes.py"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pandas")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import option_quotes  # noqa: E402

NOW = datetime(2026, 12, 31, 15, 30, tzinfo=timezone.utc)
SPOT = 200.0


def smile(strike, years):
    k = np.log(strike / SPOT)
    return 0.3 - 0.15 * k + 0.4 * k * k - 0.02 * (1 - years)


def chain(years):
    strikes = SPOT * np.arange(0.7, 1.31, 0.05)
    quotes = [
        {
            "strike": float(k),
            "bid": 4.0,
            "ask": 4.2,
            "impliedVolatility": float(smile(k, years)),
        }
        for k in strikes
    ]
    return {"calls": quotes, "puts": quotes}


def stock():
    expiries = {}
    for years in option_quotes.KNOTS:
        date = (NOW + timedelta(days=365 * years)).date().isoformat()
        expiries[date] = chain(years)
    return {"spot": SPOT, "chains": expiries}


def test_a_known_smile_is_read_back():
    found = option_quotes.read_stock("ABC", stock(), NOW)
    assert found["at_90"] == pytest.approx(smile(0.9 * SPOT, 1), abs=1e-4)
    assert found["vols"][-1] == pytest.approx(0.3, abs=1e-4)
    assert len(found["vols"]) == len(option_quotes.KNOTS)


def test_quotes_with_no_bid_are_not_used():
    dead = stock()
    for quotes in list(dead["chains"].values())[-1].values():
        for quote in quotes:
            quote["bid"] = 0.0
    assert option_quotes.read_stock("ABC", dead, NOW) is None


def test_a_stock_without_quotes_gets_the_others_median_shape():
    given = {
        "A": {"vols": [0.2, 0.2, 0.2, 0.2], "at_90": 0.22},
        "B": {"vols": [0.6, 0.5, 0.4, 0.4], "at_90": 0.44},
        "C": {"vols": [0.33, 0.33, 0.33, 0.3], "at_90": 0.33},
        "D": None,
    }
    filled = option_quotes.fill_in(given, {"D": 0.5})
    assert not filled["D"]["usable"] and filled["A"]["usable"]
    np.testing.assert_allclose(filled["D"]["vols"], [0.55, 0.55, 0.5, 0.5])
    assert filled["D"]["at_90"] == pytest.approx(0.55)


@pytest.mark.parametrize(
    "when, open_",
    [
        (datetime(2026, 12, 31, 15, 30, tzinfo=timezone.utc), True),
        (datetime(2026, 12, 31, 14, 0, tzinfo=timezone.utc), False),
        (datetime(2027, 1, 2, 15, 30, tzinfo=timezone.utc), False),
    ],
)
def test_the_market_is_open_on_weekdays_from_half_past_nine(when, open_):
    assert option_quotes.market_open(when) is open_

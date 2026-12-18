"""Pre-v1 routes kept for old clients and disabled unless explicitly enabled.

Set ``LEGACY_ROUTES_ENABLED=true`` to serve them. The current Streamlit
frontend and BlackBerry terminal use none of these endpoints.
"""

import csv
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app import settings
from app.api.v1 import PricingRequest, execute_pricing_request
from app.middleware import require_legacy_routes
from app.services.pricing_service import (
    InvalidPricingInputError,
    PricingServiceError,
    UnsupportedProductError,
)
from app.services.product_registry import (
    build_artifact_status,
    get_product_definition,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["legacy"], dependencies=[Depends(require_legacy_routes)])

HISTORY_HEADER = (
    "timestamp_utc",
    "payoff_type",
    "n_paths",
    "model_price",
    "mc_price",
    "abs_error",
    "rel_error",
    "model_time_s",
    "mc_time_s",
)
MAX_HISTORY_VALUE_CHARS = 64
MAX_HISTORY_ROWS_RETURNED = 1_000
_HISTORY_LOCK = threading.Lock()


class HistoryValidationError(ValueError):
    pass


def append_history(path: Path, row: Dict[str, Any]) -> None:
    """Append one row with the fixed header; raise on invalid input or I/O."""
    clean: dict[str, str] = {}
    for key in HISTORY_HEADER:
        value = row.get(key, "")
        text = "" if value is None else str(value)
        if len(text) > MAX_HISTORY_VALUE_CHARS:
            raise HistoryValidationError(
                f"{key} must contain at most {MAX_HISTORY_VALUE_CHARS} characters"
            )
        clean[key] = text
    with _HISTORY_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=HISTORY_HEADER)
            if write_header:
                writer.writeheader()
            writer.writerow(clean)


@router.post("/price/", deprecated=True)
def price_instrument(req: PricingRequest):
    """Price one instrument through the deprecated flat-GBM route."""
    try:
        result = execute_pricing_request(req)
    except UnsupportedProductError as exc:
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=400)
    except InvalidPricingInputError as exc:
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=422)
    except PricingServiceError as exc:
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=503)
    except Exception:
        logger.exception("legacy pricing failed")
        return JSONResponse(
            {"status": "error", "message": "pricing failed"},
            status_code=500,
        )

    try:
        append_history(
            settings.history_file(),
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "payoff_type": req.payoff_type,
                "n_paths": req.n_paths,
                "mc_price": result.get("price"),
                "mc_time_s": result.get("mc_time_s"),
            },
        )
    except Exception:
        # History is best-effort for this route; the price is still valid.
        logger.warning("could not append pricing history", exc_info=True)
    return {"status": "success", "result": result}


@router.post("/history/append", deprecated=True)
def history_append(payload: Dict[str, Any]):
    """Append one frontend-sent history row to the server-side CSV file."""
    try:
        append_history(settings.history_file(), payload)
    except HistoryValidationError as exc:
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=422)
    except Exception:
        logger.exception("history append failed")
        return JSONResponse(
            {"status": "error", "message": "history unavailable"}, status_code=500
        )
    return JSONResponse({"status": "success", "message": "Appended"}, status_code=201)


@router.get("/history", deprecated=True)
def get_history():
    """Return the most recent server-side history rows as JSON."""
    history_file = settings.history_file()
    try:
        if not history_file.exists():
            return {"status": "success", "history": []}
        with open(history_file, "r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        return {"status": "success", "history": rows[-MAX_HISTORY_ROWS_RETURNED:]}
    except Exception:
        logger.exception("history read failed")
        return JSONResponse(
            {"status": "error", "message": "history unavailable"},
            status_code=500,
        )


@router.get("/training/{payoff_type}")
def get_training_info(payoff_type: str):
    """
    Return results.json stored with the trained model for the requested payoff_type.
    """
    try:
        payoff_key = payoff_type.lower()
        results_dir = settings.results_dir()
        product = get_product_definition(payoff_key)
        if product is None:
            return JSONResponse(
                {"status": "error", "message": f"Unknown product: {payoff_type}"},
                status_code=404,
            )
        artifact_status = build_artifact_status(product, results_dir)
        if (
            not product.validated_for_pricing
            or not artifact_status["ready_for_surrogate"]
        ):
            return JSONResponse(
                {
                    "status": "error",
                    "message": "No compatible validated training artifact is available",
                },
                status_code=409,
            )
        results_path = results_dir / payoff_key / "results.json"
        if not results_path.exists():
            return JSONResponse(
                {"status": "error", "message": f"No training results for {payoff_key}"},
                status_code=404,
            )
        data = json.loads(results_path.read_text())
        return {"status": "success", "training": data.get("training", data)}
    except Exception:
        logger.exception("training metadata lookup failed")
        return JSONResponse(
            {"status": "error", "message": "training metadata unavailable"},
            status_code=500,
        )


@router.get("/payoff_explanation/{payoff_type}")
def payoff_explanation(payoff_type: str):
    """
    Return a small explanation for the selected payoff type.
    """
    try:
        t = payoff_type.lower()
        if t == "phoenix":
            payload = {
                "title": "Phoenix (Autocallable) payoff",
                "summary": (
                    "Phoenix Single v1 pays a non-memory coupon on each observation date when the underlier is at or above "
                    "the coupon barrier. It redeems principal early on the first observation at or above the autocall barrier. "
                    "If it never autocalls, principal is protected unless the knock-in barrier was touched and the final level "
                    "is below the initial level; in that case redemption is proportional to final performance."
                ),
                "latex": r"""
    \text{Informal rules (not math):}
    \begin{itemize}
      \item Pay a coupon at each observation above the coupon barrier.
      \item Redeem principal and terminate at the first observation above the autocall barrier.
      \item Maturity loss occurs only if the knock-in was touched and S_T is below S_0.
    \end{itemize}
    """,
                "notes": [
                    "Very plain meanings of common inputs:",
                    "- S0: the starting stock price when you buy the product (think 'starting point').",
                    "- r: interest rate used to discount future money back to today (small number like 0.03 for 3%).",
                    "- sigma: volatility — how jumpy the stock is. Larger sigma means the stock moves around more.",
                    "- T: time until the product ends (years).",
                    "- autocall_barrier_frac: the barrier expressed as a multiple of S0; e.g. 1.05 means 105% of S0 (the stock needs to be 5% up).",
                    "- coupon_rate: coupon per observation as a fraction of notional.",
                    "- knock_in_frac: a lower barrier (as multiple of S0); if the stock goes below this at any time it 'knocks in' and can change the final payout.",
                    "- obs_count: number of evenly spaced observation dates.",
                    "Simple example: S0=100, autocall at 105, coupon 2% — if at any check day the stock ≥105 you get ~2% and you're done early.",
                ],
            }
        elif t == "accumulator":
            payload = {
                "title": "Accumulator payoff",
                "summary": (
                    "Think of an accumulator like a simple rule that says: 'If the stock stays in a certain price range on a check day, "
                    "we pretend we bought the stock then at a small discount and keep doing this over many check days. At the end, "
                    "the payoff is basically the average of the things we accumulated (discounted back to today)."
                    "It's easiest to imagine it as a repeated buy-at-a-discount program that only activates when the price is inside the band."
                ),
                "latex": r"""
    \text{Informal: average of discounted prices on observation days where the price stayed inside the band.}
    """,
                "notes": [
                    "- upper_barrier_frac / lower_barrier_frac: define the price band (multiples of S0).",
                    "- participation_rate: how much you participate in the stock return (a higher number can mean a larger effective exposure).",
                    "- obs_frequency: how often observations/checks happen (e.g., every 0.25 years).",
                    "Simple example: if S0=100 and the band is [95,105], then on any check day the price between 95 and 105 causes an accumulation event (we count that price into the average).",
                ],
            }
        elif t == "barrier":
            payload = {
                "title": "Down-and-out barrier option (simple)",
                "summary": (
                    "A barrier option is like a normal option (you have the right to buy or sell a stock at a fixed price K at the end), "
                    "but with a twist: if the stock ever touches a special barrier level during the life of the option, the option "
                    "can become worthless (it 'knocks out'). So you only get the usual option payoff at the end if the barrier was never hit."
                ),
                "latex": r"""
    \text{Informal rules:}
    \begin{itemize}
      \item If the barrier is hit at any time before expiry, payoff = 0 (the option 'dies').
      \item Otherwise, at maturity a call pays max(S_T - K, 0) and a put pays max(K - S_T, 0).
    \end{itemize}
    """,
                "notes": [
                    "- K: the strike — the price at which you can buy (call) or sell (put) at maturity.",
                    "- barrier_frac: barrier level as multiple of S0 (e.g., 0.8 means 80% of the starting price).",
                    "- option type: 'call' = right to buy, 'put' = right to sell.",
                    "- If you are new: think of the barrier as a safety check — touch it and the option disappears.",
                ],
            }
        elif t == "decumulator":
            payload = {
                "title": "Decumulator (opposite of accumulator)",
                "summary": (
                    "A decumulator is the flip side of the accumulator. Instead of acting when the price is inside a band, "
                    "it acts when the price is outside the band. You can think of it as a rule that 'sells' or realizes exposure "
                    "when the price moves outside a comfortable range. The final payoff aggregates those events (again averaged/discounted)."
                ),
                "latex": r"""
    \text{Informal: average of discounted events where the price was outside the allowed band.}
    """,
                "notes": [
                    "- upper_barrier_frac / lower_barrier_frac: define the band; decumulator triggers when price is outside this range.",
                    "- participation_rate: scales how strongly each triggered event contributes to payoff.",
                    "Simple example: if band is [95,105] and price is 110 on an observation day, the decumulator counts that day into the payoff (you 'sell' or realize value).",
                ],
            }
        else:
            return JSONResponse(
                {"status": "error", "message": f"No explanation for '{payoff_type}'"},
                status_code=404,
            )
        return {"status": "success", "explanation": payload}
    except Exception:
        logger.exception("payoff explanation failed")
        return JSONResponse(
            {"status": "error", "message": "payoff explanation unavailable"},
            status_code=500,
        )

import logging

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from src.final.market import (
    EQUITY_GBM_FLAT_MODEL_VERSION,
    EQUITY_GBM_PIECEWISE_MODEL_VERSION,
    EQUITY_MARKET_SNAPSHOT_VERSION,
    EQUITY_MARKET_SCENARIO_VERSION,
    EQUITY_MARKET_TERM_STRUCTURE_VERSION,
    EQUITY_RESEARCH_MARKET_VERSION,
    EQUITY_RISK_ANALYTICS_VERSION,
)
from app.api.bb import router as bb_api_router
from app.api.legacy import router as legacy_router
from app.api.v1 import router as api_v1_router
from app.bb.routes import router as blackberry_router
from app.middleware import (
    configure_logging,
    observe_request,
    protect_request,
    protection_status,
    require_bb_terminal,
)
from app.services.live_market_data import get_live_market_data_status
from app.services.market_snapshot_store import get_market_snapshot_store_status
from app.services.operations_monitoring import (
    OPERATIONS_MONITORING_VERSION,
    operations_monitor,
)
from app.services.diagnostics_service import PHOENIX_DIAGNOSTICS_VERSION
from app.services.research_market_data import get_research_market_data_status
from app.services.surrogate_service import get_surrogate_status
from app.services.surrogate_monitoring import get_surrogate_monitoring_status
from app.services.expanded_shadow_monitoring import (
    get_expanded_shadow_monitoring_status,
)
from app.services.expanded_shadow_service import get_expanded_shadow_status
from app.services.product_registry import get_product_definition
from app.services.shadow_runtime import telemetry_writer

configure_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="ML Pricer API", version="0.6.0")
app.include_router(api_v1_router)
app.include_router(legacy_router)
# The BlackBerry terminal is a trusted-LAN demo; BB_TERMINAL_ENABLED opts in.
app.include_router(bb_api_router, dependencies=[Depends(require_bb_terminal)])
app.include_router(blackberry_router, dependencies=[Depends(require_bb_terminal)])


# Middleware registered later wraps earlier middleware, so observation runs
# first and every protection decision is logged with the request id.
@app.middleware("http")
async def protect(request: Request, call_next):
    return await protect_request(request, call_next)


@app.middleware("http")
async def observe(request: Request, call_next):
    return await observe_request(
        request,
        call_next,
        on_started=operations_monitor.request_started,
        on_finished=lambda status_code, duration_ms: (
            operations_monitor.request_finished(
                status_code=status_code, duration_ms=duration_ms
            )
        ),
    )


@app.get("/")
def root():
    return {
        "service": "ml-pricer",
        "status": "online",
        "version": app.version,
        "docs": "/docs",
    }


@app.get("/health/live", include_in_schema=False)
async def health_live():
    # async so liveness never waits behind a saturated worker thread pool.
    return {"status": "alive"}


@app.get("/health/ready", include_in_schema=False)
def health_ready():
    product = get_product_definition("phoenix")
    operations = operations_monitor.snapshot()
    snapshot_store = get_market_snapshot_store_status()
    # Readiness covers what the reference price needs. Shadow models and
    # upstream market data are optional and reported without failing it.
    failures = []
    if product is None or not product.reference_pricing_enabled:
        failures.append("reference pricing is unavailable")
    if not snapshot_store.get("available"):
        failures.append("market snapshot store is unavailable")
    payload = {
        "status": "not_ready" if failures else "ready",
        "failures": failures,
        "pricing_method": "monte_carlo_reference",
        "contract_version": product.contract_version if product else "unavailable",
        "contract_versions": (
            [product.contract_version, *product.additional_contract_versions]
            if product
            else []
        ),
        "diagnostics_version": PHOENIX_DIAGNOSTICS_VERSION,
        "market_snapshot_version": EQUITY_MARKET_SNAPSHOT_VERSION,
        "market_term_structure_version": EQUITY_MARKET_TERM_STRUCTURE_VERSION,
        "research_market_version": EQUITY_RESEARCH_MARKET_VERSION,
        "scenario_version": EQUITY_MARKET_SCENARIO_VERSION,
        "risk_analytics_version": EQUITY_RISK_ANALYTICS_VERSION,
        "market_model_version": EQUITY_GBM_FLAT_MODEL_VERSION,
        "market_model_versions": [
            EQUITY_GBM_FLAT_MODEL_VERSION,
            EQUITY_GBM_PIECEWISE_MODEL_VERSION,
        ],
        "market_data": get_live_market_data_status(),
        "research_market": get_research_market_data_status(),
        "market_snapshot_store": snapshot_store,
        "surrogate_shadow": get_surrogate_status(),
        "surrogate_monitoring": get_surrogate_monitoring_status(),
        "expanded_surrogate_shadow": get_expanded_shadow_status(),
        "expanded_surrogate_monitoring": get_expanded_shadow_monitoring_status(),
        "operations_monitoring": {
            "version": OPERATIONS_MONITORING_VERSION,
            "uptime_seconds": operations["uptime_seconds"],
        },
    }
    if failures:
        return JSONResponse(payload, status_code=503)
    return payload


@app.get("/health/metrics", include_in_schema=False)
def health_metrics():
    return {
        "status": "ok",
        "operations": operations_monitor.snapshot(),
        "protection": protection_status(),
        "market_snapshot_store": get_market_snapshot_store_status(),
        "market_data": get_live_market_data_status(),
        "research_market": get_research_market_data_status(),
        "surrogate_shadow": get_surrogate_status(),
        "surrogate_monitoring": get_surrogate_monitoring_status(),
        "expanded_surrogate_shadow": get_expanded_shadow_status(),
        "expanded_surrogate_monitoring": get_expanded_shadow_monitoring_status(),
        "shadow_telemetry_writer": telemetry_writer.status(),
    }

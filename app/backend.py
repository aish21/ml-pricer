import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.final.market import (
    EQUITY_GBM_PIECEWISE_MODEL_VERSION,
    EQUITY_MARKET_SCENARIO_VERSION,
    EQUITY_MARKET_TERM_STRUCTURE_VERSION,
    EQUITY_RESEARCH_MARKET_VERSION,
    EQUITY_RISK_ANALYTICS_VERSION,
)
from src.final.phoenix_contract import PHOENIX_SINGLE_V3_CONTRACT_VERSION
from app.api.v2 import router as api_router
from app.api.worst_of import router as worst_of_router
from app.middleware import (
    configure_logging,
    observe_request,
    protect_request,
    protection_status,
)
from app.settings import cors_allowed_origins
from app.services.live_market_data import get_live_market_data_status
from app.services.market_snapshot_store import get_market_snapshot_store_status
from app.services.operations_monitoring import (
    OPERATIONS_MONITORING_VERSION,
    operations_monitor,
)
from app.services.diagnostics_service import PHOENIX_DIAGNOSTICS_VERSION
from app.services.research_market_data import get_research_market_data_status
from app.services.expanded_shadow_monitoring import (
    get_expanded_shadow_monitoring_status,
)
from app.services.expanded_shadow_service import get_expanded_shadow_status
from app.services.shadow_runtime import telemetry_writer
from app.services.worst_of_service import hedge_network

configure_logging()
logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    app = FastAPI(title="ML Pricer API", version="0.7.0")
    app.include_router(api_router)
    app.include_router(worst_of_router)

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
        operations = operations_monitor.snapshot()
        snapshot_store = get_market_snapshot_store_status()
        # Readiness covers what the reference price needs. Shadow models and
        # upstream market data are optional and reported without failing it.
        failures = []
        if not snapshot_store.get("available"):
            failures.append("market snapshot store is unavailable")
        payload = {
            "status": "not_ready" if failures else "ready",
            "failures": failures,
            "pricing_method": "monte_carlo_reference",
            "contract_version": PHOENIX_SINGLE_V3_CONTRACT_VERSION,
            "contract_versions": [PHOENIX_SINGLE_V3_CONTRACT_VERSION],
            "diagnostics_version": PHOENIX_DIAGNOSTICS_VERSION,
            "market_term_structure_version": EQUITY_MARKET_TERM_STRUCTURE_VERSION,
            "research_market_version": EQUITY_RESEARCH_MARKET_VERSION,
            "scenario_version": EQUITY_MARKET_SCENARIO_VERSION,
            "risk_analytics_version": EQUITY_RISK_ANALYTICS_VERSION,
            "market_model_version": EQUITY_GBM_PIECEWISE_MODEL_VERSION,
            "market_data": get_live_market_data_status(),
            "research_market": get_research_market_data_status(),
            "market_snapshot_store": snapshot_store,
            "expanded_surrogate_shadow": get_expanded_shadow_status(),
            "expanded_surrogate_monitoring": get_expanded_shadow_monitoring_status(),
            # Without it the page still prices, so it does not fail readiness.
            "worst_of_hedge_network": (
                "available" if hedge_network() else "unavailable"
            ),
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
            "expanded_surrogate_shadow": get_expanded_shadow_status(),
            "expanded_surrogate_monitoring": get_expanded_shadow_monitoring_status(),
            "shadow_telemetry_writer": telemetry_writer.status(),
        }

    # Added last so it is outermost: preflights are answered before the
    # protection layer, and 429/503 responses still carry the CORS headers.
    origins = cors_allowed_origins()
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST"],
            allow_headers=["content-type"],
            expose_headers=["x-request-id"],
            max_age=600,
        )
    return app


app = create_app()

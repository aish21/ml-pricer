"""Central runtime configuration for the API process.

Every setting is read from the environment at call time rather than frozen at
import. That keeps container configuration, tests (``monkeypatch.setenv``) and
long-running processes consistent, and the reads are cheap dictionary lookups.

Add new environment variables here instead of calling ``os.getenv`` in service
modules, so the full configuration surface stays discoverable in one place.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def env_text(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return default if value is None else value.strip()


def env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    return default


def env_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return min(max(value, minimum), maximum)


def env_float(name: str, default: float, *, minimum: float, maximum: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    if not math.isfinite(value):
        return default
    return min(max(value, minimum), maximum)


def env_path(name: str, default: Path) -> Path:
    configured = env_text(name)
    return Path(configured) if configured else default


# --- Public surface ---------------------------------------------------------


def bb_terminal_enabled() -> bool:
    """Serve ``/bb`` and ``/api/bb``. Off by default: a trusted-LAN demo only."""
    return env_flag("BB_TERMINAL_ENABLED", False)


def legacy_routes_enabled() -> bool:
    """Serve the pre-v1 routes (``/price/``, ``/history*``, ``/training``...)."""
    return env_flag("LEGACY_ROUTES_ENABLED", False)


# --- Abuse protection -------------------------------------------------------


def max_concurrent_compute() -> int:
    """Monte Carlo and market-data requests allowed to run at the same time."""
    return env_int("MAX_CONCURRENT_COMPUTE", 4, minimum=1, maximum=256)


def compute_queue_timeout_seconds() -> float:
    """How long a compute request may wait for a free slot before a 503."""
    return env_float("COMPUTE_QUEUE_TIMEOUT_S", 10.0, minimum=0.0, maximum=300.0)


def rate_limit_per_minute() -> int:
    """Compute requests per client per minute; ``0`` disables the limiter.

    The Streamlit frontend calls the API server-side, so every frontend user
    shares one client address. Keep this generous enough for that traffic.
    """
    return env_int("RATE_LIMIT_PER_MINUTE", 120, minimum=0, maximum=1_000_000)


def max_request_body_bytes() -> int:
    return env_int("MAX_REQUEST_BODY_BYTES", 256_000, minimum=1_024, maximum=50_000_000)


def run_store_max_rows() -> int:
    """Retained analysis runs; older rows are pruned on insert."""
    return env_int("MODEL_RUN_STORE_MAX_ROWS", 10_000, minimum=10, maximum=10_000_000)


def log_level() -> str:
    level = env_text("LOG_LEVEL", "INFO").upper()
    return (
        level if level in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"} else "INFO"
    )


# --- Shadow models ---------------------------------------------------------


def phoenix_surrogate_timeout_ms() -> float:
    """Latency budget for the price-first Phoenix shadow inference."""
    return env_float("PHOENIX_SURROGATE_TIMEOUT_MS", 25.0, minimum=1.0, maximum=1_000.0)


# --- Storage locations ------------------------------------------------------


def results_dir() -> Path:
    return env_path("MODEL_RESULTS_DIR", REPO_ROOT / "final" / "results")


def history_file() -> Path:
    return env_path("MODEL_HISTORY_FILE", DATA_DIR / "pricing_history.csv")


def run_store_file() -> Path:
    return env_path("MODEL_RUN_STORE_FILE", DATA_DIR / "pricing_runs.sqlite3")


def market_snapshot_store_file() -> Path:
    return env_path("MARKET_SNAPSHOT_STORE_FILE", DATA_DIR / "market_snapshots.sqlite3")

import threading
import time

from fastapi.testclient import TestClient

import app.services.expanded_shadow_service as expanded
import src.final.expanded_shadow_runtime as artifact_runtime
from app.backend import app
from app.services.expanded_shadow_monitoring import record_expanded_shadow_observation
from app.services.expanded_shadow_service import (
    evaluate_expanded_shadow,
    get_expanded_shadow_status,
)
from app.services.pricing_service import price_phoenix_v3_with_term_structure
from app.services.shadow_runtime import (
    BackgroundTelemetryWriter,
    ShadowTimeoutError,
    run_with_timeout,
)
from unittests.test_expanded_shadow_service import make_market, phoenix_contract

client = TestClient(app)


def _count_artifact_loads(monkeypatch):
    calls = []
    original = artifact_runtime._validate_node

    def counting_validate(node, feature_count, depth=0):
        if depth == 0:
            calls.append(1)
        return original(node, feature_count, depth)

    monkeypatch.setattr(artifact_runtime, "_validate_node", counting_validate)
    return calls


def test_the_pinned_artifact_stays_cached_across_status_calls(monkeypatch):
    with artifact_runtime._CACHE_LOCK:
        artifact_runtime._CACHE.clear()
    loads = _count_artifact_loads(monkeypatch)

    first = get_expanded_shadow_status()
    loads_after_first = len(loads)
    second = get_expanded_shadow_status()

    assert all(item["artifact_available"] for item in first["products"].values())
    assert loads_after_first > 0
    assert len(loads) == loads_after_first, "status reloaded a cached artifact"
    assert second == first
    assert len(artifact_runtime._CACHE) == 1


def test_unsampled_requests_never_load_the_artifact(monkeypatch):
    monkeypatch.setenv("PHOENIX_V3_SHADOW_ENABLED", "true")
    monkeypatch.setenv("PHOENIX_V3_SHADOW_SAMPLE_RATE", "0")

    def fail_load(*_args, **_kwargs):
        raise AssertionError("artifact loaded for an unsampled request")

    monkeypatch.setattr(expanded, "_load_model", fail_load)
    result = evaluate_expanded_shadow(
        product_key="phoenix_v3",
        market=make_market(),
        contract=phoenix_contract(),
        reference_price=1.0,
        reference_standard_error=0.01,
        reference_latency_ms=20.0,
    )

    assert result["status"] == "not_sampled"


def test_slow_inference_returns_timeout_without_waiting(monkeypatch):
    monkeypatch.setenv("PHOENIX_V3_SHADOW_ENABLED", "true")
    monkeypatch.setenv("PHOENIX_V3_SHADOW_SAMPLE_RATE", "1")
    monkeypatch.setenv("EXPANDED_SURROGATE_TIMEOUT_MS", "5")
    release = threading.Event()
    model = expanded._load_model(
        "phoenix_v3", expanded.ExpandedShadowSettings.from_env("phoenix_v3")
    )
    monkeypatch.setattr(
        type(model), "predict", lambda self, vector: release.wait(2.0) or 1.0
    )

    started = time.perf_counter()
    result = evaluate_expanded_shadow(
        product_key="phoenix_v3",
        market=make_market(),
        contract=phoenix_contract(),
        reference_price=1.0,
        reference_standard_error=0.01,
        reference_latency_ms=20.0,
    )
    elapsed = time.perf_counter() - started
    release.set()

    assert result["status"] == "timeout"
    assert result["used_for_price"] is False
    assert elapsed < 1.0


def test_run_with_timeout_raises_for_slow_functions():
    release = threading.Event()
    try:
        run_with_timeout(release.wait, 0.01, 2.0)
    except ShadowTimeoutError:
        pass
    else:
        raise AssertionError("expected a shadow timeout")
    finally:
        release.set()


def test_writer_runs_in_background_and_drops_when_backlog_is_full():
    writer = BackgroundTelemetryWriter(max_pending=1)
    release = threading.Event()
    calls = []

    def slow_write(**kwargs):
        release.wait(2.0)
        calls.append(kwargs)
        return True

    started = time.perf_counter()
    assert writer.submit(slow_write, value=1) is True
    assert writer.submit(slow_write, value=2) is False
    assert time.perf_counter() - started < 0.5
    release.set()

    assert writer.flush(timeout_s=5.0)
    assert calls == [{"value": 1}]
    assert writer.status()["written"] == 1
    assert writer.status()["dropped"] == 1
    assert writer.status()["pending"] == 0


def test_writer_counts_failures_without_raising():
    writer = BackgroundTelemetryWriter()

    def broken_write(**_kwargs):
        raise RuntimeError("database locked")

    assert writer.submit(broken_write) is True
    assert writer.flush(timeout_s=5.0)
    assert writer.status()["failed"] == 1


def test_pricing_queues_telemetry_instead_of_writing_inline(monkeypatch, tmp_path):
    database = tmp_path / "expanded.sqlite3"
    monkeypatch.setenv("PHOENIX_V3_SHADOW_ENABLED", "true")
    monkeypatch.setenv("PHOENIX_V3_SHADOW_SAMPLE_RATE", "1")
    monkeypatch.setenv("EXPANDED_SURROGATE_TELEMETRY_ENABLED", "true")
    monkeypatch.setenv("EXPANDED_SURROGATE_TELEMETRY_DB", str(database))
    queued = []

    def capture(function, /, **kwargs):
        queued.append((function, kwargs))
        return True

    monkeypatch.setattr(
        "app.services.shadow_runtime.telemetry_writer.submit", capture, raising=True
    )

    result = price_phoenix_v3_with_term_structure(
        make_market(), phoenix_contract(), n_paths=100
    )

    assert result["surrogate_shadow"]["telemetry_status"] == "queued"
    assert not database.exists(), "telemetry was written on the request path"
    function, kwargs = queued[0]
    assert function is record_expanded_shadow_observation
    assert function(**kwargs) is True
    assert database.exists()


def test_disabled_telemetry_is_reported_without_queueing(monkeypatch):
    monkeypatch.setenv("PHOENIX_V3_SHADOW_ENABLED", "true")
    monkeypatch.setenv("PHOENIX_V3_SHADOW_SAMPLE_RATE", "1")
    monkeypatch.delenv("EXPANDED_SURROGATE_TELEMETRY_ENABLED", raising=False)

    result = price_phoenix_v3_with_term_structure(
        make_market(), phoenix_contract(), n_paths=100
    )

    assert result["surrogate_shadow"]["telemetry_status"] == "disabled"


def test_readiness_fails_when_the_snapshot_store_is_unavailable(monkeypatch, tmp_path):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("file", encoding="utf-8")
    monkeypatch.setenv("MARKET_SNAPSHOT_STORE_FILE", str(blocker / "snapshots.sqlite3"))

    response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert "market snapshot store is unavailable" in response.json()["failures"]

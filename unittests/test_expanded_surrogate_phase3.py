from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from src.final.audit_ledger import AuditReuseError, read_ledger
from src.final.expanded_surrogate_phase3 import (
    TAIL_REGIME,
    ExpandedSurrogatePhase3Error,
    Phase3Config,
    _Fit,
    _select,
    _specs,
    run_phase3,
)

TINY = Phase3Config(
    standard_chunks=2,
    tail_chunks=1,
    chunk_samples=32,
    training_paths_per_replication=8,
    training_label_replications=2,
    validation_samples=128,
    audit_samples=16,
    evaluation_paths_per_replication=8,
    evaluation_label_replications=2,
    capacity_grid=((3, 5), (7, 5)),
    latency_rows=20,
    bootstrap_resamples=100,
)


@pytest.mark.parametrize(
    "overrides",
    [
        {"tail_chunks": 2},
        {"tail_chunks": 0},
        {"capacity_grid": ()},
        {"capacity_grid": ((1, 10),)},
        {"latency_rows": 129},
    ],
)
def test_config_rejects_unusable_designs(overrides):
    with pytest.raises(ExpandedSurrogatePhase3Error):
        replace(TINY, **overrides)


def test_training_arms_cost_the_same_and_only_the_tail_chunk_is_targeted():
    specs = _specs("phoenix_v3", Phase3Config())
    training = [
        spec for name, spec in specs.items() if name.startswith(("standard", "tail"))
    ]

    assert {
        s.samples * s.paths_per_replication * s.label_replications for s in training
    } == {16_000 * 128}
    assert specs["tail_0"].regime_weights == ((TAIL_REGIME, 1.0),)
    assert all(specs[f"standard_{c}"].regime_weights is None for c in range(8))
    seeds = [spec.dataset_seed for spec in specs.values()]
    assert len(set(seeds)) == len(seeds)


def _fit(mae: float, latency: float, eligible: bool) -> _Fit:
    return _Fit(
        arm="standard",
        num_leaves=31,
        trees=1_000,
        model=None,
        profile={"eligible": eligible, "predict_p95_ms": latency},
        validation_errors=None,
        validation={"overall": {"mae": mae}},
    )


def test_selection_ignores_candidates_that_cannot_serve():
    best_but_slow = _fit(0.005, 9.0, eligible=False)
    servable = _fit(0.007, 2.0, eligible=True)
    tied_but_faster = _fit(0.007, 1.0, eligible=True)

    assert _select([best_but_slow, servable, tied_but_faster]) is tied_but_faster
    with pytest.raises(ExpandedSurrogatePhase3Error):
        _select([best_but_slow])


def test_tiny_study_audits_one_candidate_once(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    kwargs = {
        "products": ("phoenix_v3",),
        "output_root": tmp_path / "data",
        "report_path": tmp_path / "report.json",
        "ledger_path": ledger,
    }

    report = run_phase3(TINY, **kwargs)

    result = report["products"]["phoenix_v3"]
    assert report["research_only"] is True and report["runtime_approved"] is False
    assert len(result["candidates"]) == 4
    assert result["data"]["arm_cases"] == {"standard": 64, "tail_enriched": 64}
    shares = result["data"]["arm_rate_tail_share"]
    assert shares["tail_enriched"] > shares["standard"]
    audit = result["audit"]
    assert audit["verdict"] in {"PASS", "FAIL"}
    assert audit["ledger"]["first_opening"] is True
    assert audit["serving_parity_max_abs_error"] <= 1e-12
    model = Path(result["model"]["path"])
    assert (
        result["model"]["sha256"] == f"sha256:{sha256(model.read_bytes()).hexdigest()}"
    )
    assert [entry["candidate_id"] for entry in read_ledger(ledger)] == [
        audit["candidate_id"]
    ]

    # The same audit cannot be shown to a different candidate.
    with pytest.raises(AuditReuseError):
        run_phase3(replace(TINY, capacity_grid=((15, 7),)), **kwargs)

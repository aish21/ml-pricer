import pytest

from src.final.audit_ledger import AuditReuseError, open_sealed_audit, read_ledger
from src.final.expanded_shadow_reaudit import _audit_dataset_id, run_reaudit


def _small_reaudit(tmp_path, **overrides):
    options = {
        "samples": 6,
        "paths_per_replication": 64,
        "label_replications": 2,
        "ledger_path": tmp_path / "ledger.jsonl",
        "output_path": tmp_path / "reaudit.json",
        "products": ("barrier_reverse_convertible",),
    }
    options.update(overrides)
    return run_reaudit(**options)


def test_reaudit_scores_the_runtime_artifact_against_the_production_teacher(
    tmp_path,
):
    report = _small_reaudit(tmp_path)

    assert report["runtime_policy_changed"] is False
    assert report["teacher"]["production_steps"] == 252
    product = report["products"][0]
    assert product["artifact_id"].startswith("sha256:")
    assert product["cases_drawn"] == 6
    assert product["cases_in_domain"] + sum(product["domain_rejections"].values()) == 6
    if product["cases_in_domain"] >= 2:
        assert set(product["gates"]) == {
            "mae",
            "p95_absolute_error",
            "p95_runtime_latency_ms",
        }
        mae = product["confidence_intervals"]["mae"]
        assert mae["low"] <= mae["estimate"] <= mae["high"]
    assert (tmp_path / "reaudit.json").is_file()
    assert read_ledger(tmp_path / "ledger.jsonl")[0]["candidate_id"] == (
        product["artifact_id"]
    )


def test_reaudit_set_cannot_be_reused_for_another_candidate(tmp_path):
    report = _small_reaudit(tmp_path, output_path=None)
    product = report["products"][0]

    with pytest.raises(AuditReuseError):
        open_sealed_audit(
            audit_dataset_id=product["audit_dataset_id"],
            candidate_id="sha256:successor",
            purpose="tuning",
            ledger_path=tmp_path / "ledger.jsonl",
        )
    # The identical re-run is allowed and reproduces the same audit set.
    again = _small_reaudit(tmp_path, output_path=None)["products"][0]
    assert again["audit_dataset_id"] == product["audit_dataset_id"]
    assert again["ledger"]["first_opening"] is False
    for name in ("mae", "p95_absolute_error", "bias"):
        assert again["metrics"][name] == product["metrics"][name]


def test_audit_dataset_id_depends_on_the_sampling_inputs():
    base = dict(samples=10, seed=1, paths_per_replication=64, label_replications=2)
    assert _audit_dataset_id("phoenix_v3", **base) != _audit_dataset_id(
        "phoenix_v3", **{**base, "seed": 2}
    )
    assert _audit_dataset_id("phoenix_v3", **base) != _audit_dataset_id(
        "barrier_reverse_convertible", **base
    )

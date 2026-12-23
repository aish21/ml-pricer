import pytest

from benchmarks.load_test import Sample, arrival_times, choose_slots, summarise


def test_summary_counts_only_answers_within_the_deadline():
    samples = [Sample(100, 200), Sample(900, 200), Sample(1200, 200), Sample(5, 503)]
    summary = summarise(samples, seconds=2.0)

    assert summary["goodput_per_s"] == 1.0
    assert summary["late_share"] == 0.25
    assert summary["refused_share"] == 0.25
    assert summary["error_share"] == 0.0
    assert summary["p50_ms"] == 900  # over the priced requests only


def test_summary_reports_errors_and_survives_no_prices():
    summary = summarise([Sample(30_000, None), Sample(5, 500)], seconds=1.0)

    assert summary["error_share"] == 1.0
    assert summary["p99_ms"] is None
    assert summary["goodput_per_s"] == 0.0


def test_slot_choice_prefers_fewer_slots_within_five_percent():
    assert choose_slots({1: 40.0, 2: 58.0, 4: 60.0}) == 2
    assert choose_slots({1: 40.0, 2: 50.0, 4: 60.0}) == 4


def test_arrivals_repeat_and_average_the_stated_rate():
    times = arrival_times(rate=50.0, seconds=100.0, seed=1)

    assert times == arrival_times(rate=50.0, seconds=100.0, seed=1)
    assert times == sorted(times)
    assert times[-1] < 100.0
    assert len(times) == pytest.approx(5000, rel=0.05)

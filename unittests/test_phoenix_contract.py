import pytest

from src.final.phoenix_contract import (
    PhoenixContractValidationError,
    PhoenixSingleV3Contract,
)


def make_contract(**overrides):
    values = {
        "reference_level": 100.0,
        "maturity_years": 1.0,
        "observation_times_years": (0.25, 0.5, 0.75, 1.0),
        "autocall_barrier_fracs": (1.10, 1.05, 1.0, 1.0),
        "coupon_barrier_frac": 0.8,
        "coupon_rate": 0.02,
        "knock_in_frac": 0.6,
        "prior_knock_in_breached": False,
        "memory_coupon": True,
        "unpaid_coupon_count": 2,
    }
    values.update(overrides)
    return PhoenixSingleV3Contract(**values)


def test_contract_has_stable_content_identity():
    first = make_contract()
    second = make_contract()

    assert first.contract_version == "phoenix-single-v3"
    assert first.contract_id == second.contract_id
    assert first.contract_id.startswith("sha256:")


def test_contract_preserves_memory_and_stepdown_state_in_identity():
    contract = make_contract()
    payload = contract.to_dict()

    assert payload["autocall_stepdown"] == pytest.approx(0.10)
    assert payload["unpaid_coupon_count"] == 2
    assert payload["remaining_observation_count"] == 4
    assert contract.contract_id != make_contract(unpaid_coupon_count=1).contract_id


def test_contract_identity_changes_with_historical_knock_in_state():
    protected = make_contract(prior_knock_in_breached=False)
    breached = make_contract(prior_knock_in_breached=True)

    assert protected.contract_id != breached.contract_id


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"reference_level": 0.0}, "reference_level"),
        (
            {"observation_times_years": (), "autocall_barrier_fracs": ()},
            "must not be empty",
        ),
        (
            {
                "observation_times_years": (0.5, 0.4, 1.0),
                "autocall_barrier_fracs": (1.0, 1.0, 1.0),
            },
            "strictly increasing",
        ),
        (
            {
                "observation_times_years": (0.25, 0.75),
                "autocall_barrier_fracs": (1.0, 1.0),
            },
            "final observation time",
        ),
        ({"prior_knock_in_breached": 1}, "must be boolean"),
        ({"autocall_barrier_fracs": (1.1, 1.05)}, "one barrier per observation"),
        ({"autocall_barrier_fracs": (1.0, 1.05, 1.0, 1.0)}, "step down"),
        ({"memory_coupon": False, "unpaid_coupon_count": 1}, "must be zero"),
    ],
)
def test_contract_rejects_incomplete_or_ambiguous_state(overrides, message):
    with pytest.raises(PhoenixContractValidationError, match=message):
        make_contract(**overrides)

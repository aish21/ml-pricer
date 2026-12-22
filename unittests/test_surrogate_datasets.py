import pytest

from src.final.expanded_surrogate_phase2 import (
    ExpandedSurrogatePhase2Error,
    Phase2Config,
    build_dataset,
)
from src.final.surrogate_datasets import DatasetSpec, build_datasets, derive_seed

CONFIG = Phase2Config(compare_incumbent=False)
TAIL = (("rate_tail_low_volatility", 1.0),)


def _spec(**overrides) -> DatasetSpec:
    values = {
        "product_key": "phoenix_v3",
        "role": "development",
        "samples": 8,
        "paths_per_replication": 8,
        "label_replications": 2,
        "extended_fraction": 1.0,
        "dataset_seed": 11,
        "label_seed": 12,
    }
    return DatasetSpec(**{**values, **overrides})


def test_derive_seed_is_stable_and_key_specific():
    assert derive_seed(1, 2, 3) == derive_seed(1, 2, 3)
    assert len({derive_seed(1, 2, 3), derive_seed(1, 3, 2), derive_seed(2, 2, 3)}) == 3


def test_regime_weights_target_one_regime_and_change_the_dataset_identity(tmp_path):
    standard, tail = build_datasets(
        [_spec(), _spec(regime_weights=TAIL)], CONFIG, tmp_path, workers=1
    )

    assert set(tail.market_regimes) == {"rate_tail_low_volatility"}
    assert len(set(standard.market_regimes)) > 1
    assert tail.dataset_id != standard.dataset_id
    assert tail.metadata["extended_regime_weights"] == dict(TAIL)


def test_cache_returns_the_spec_it_was_asked_for(tmp_path):
    first = build_datasets([_spec(regime_weights=TAIL)], CONFIG, tmp_path, workers=1)
    again = build_datasets(
        [_spec(), _spec(regime_weights=TAIL)], CONFIG, tmp_path, workers=1
    )

    assert again[1].dataset_id == first[0].dataset_id
    assert again[0].dataset_id != first[0].dataset_id
    assert again[1].label_standard_errors.tolist() == (
        first[0].label_standard_errors.tolist()
    )


@pytest.mark.parametrize(
    "weights",
    [
        {"core": 1.0},
        {"rate_tail_low_volatility": 0.5},
        {"rate_tail_low_volatility": 1.5, "high_dividend": -0.5},
        {},
    ],
)
def test_invalid_regime_weights_are_rejected(weights):
    with pytest.raises(ExpandedSurrogatePhase2Error):
        build_dataset(
            "phoenix_v3",
            role="development",
            samples=4,
            paths_per_replication=8,
            extended_fraction=1.0,
            config=CONFIG,
            dataset_seed=1,
            label_seed=2,
            regime_weights=weights,
        )

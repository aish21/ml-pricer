"""Parallel, cached construction of labelled surrogate datasets.

Every study that labels data with the Phase 2 teacher describes each dataset
as a ``DatasetSpec``. This module labels the specs across processes and caches
them through the Phase 2 dataset cache.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from src.final.expanded_surrogate_phase2 import (
    Phase2Config,
    Phase2Dataset,
    build_dataset,
    save_dataset,
)


@dataclass(frozen=True)
class DatasetSpec:
    product_key: str
    role: str
    samples: int
    paths_per_replication: int
    label_replications: int
    extended_fraction: float
    dataset_seed: int
    label_seed: int
    # Extended-regime mixture as (regime, weight) pairs; None keeps Phase 2's.
    regime_weights: tuple[tuple[str, float], ...] | None = None


def derive_seed(study_seed: int, *keys: int) -> int:
    """A uint32 seed that is independent for every distinct key tuple."""
    sequence = np.random.SeedSequence([study_seed, *keys])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _build(spec: DatasetSpec, config: Phase2Config, output_root: Path) -> Phase2Dataset:
    dataset = build_dataset(
        spec.product_key,
        role=spec.role,
        samples=spec.samples,
        paths_per_replication=spec.paths_per_replication,
        extended_fraction=spec.extended_fraction,
        config=replace(config, label_replications=spec.label_replications),
        dataset_seed=spec.dataset_seed,
        label_seed=spec.label_seed,
        output_root=output_root,
        regime_weights=(
            None if spec.regime_weights is None else dict(spec.regime_weights)
        ),
    )
    save_dataset(dataset, output_root)
    return dataset


def build_datasets(
    specs: Sequence[DatasetSpec],
    config: Phase2Config,
    output_root: Path,
    workers: int,
) -> list[Phase2Dataset]:
    """Label (or load from cache) every spec, in order, on ``workers`` processes."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if workers == 1:
        return [_build(spec, config, output_root) for spec in specs]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(
            executor.map(
                _build,
                specs,
                [config] * len(specs),
                [output_root] * len(specs),
            )
        )

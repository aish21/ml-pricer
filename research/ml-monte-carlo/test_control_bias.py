"""Checks on the bias check itself. Run with pytest from the root."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

from check_control_bias import block_means  # noqa: E402
from classical import remove_controls  # noqa: E402


def test_only_coefficients_from_the_same_block_add_bias():
    """The payoff is the control's square, so its mean is 1 and the fit is curved."""
    rng = np.random.default_rng(0)
    control = rng.exponential(size=(40_000, 20)) - 1
    own, others = block_means(control**2, control[:, None, :])
    error = others.std() / np.sqrt(others.size)
    assert others.mean() == pytest.approx(1, abs=4 * error)
    assert own.mean() < 1 - 10 * error


def test_the_block_coefficients_are_those_of_the_engine():
    rng = np.random.default_rng(1)
    controls = rng.standard_normal((3, 2, 50))
    samples = controls.sum(axis=1) + rng.standard_normal((3, 50))
    own, _ = block_means(samples, controls)
    engine = [remove_controls(s, c).mean() for s, c in zip(samples, controls)]
    np.testing.assert_allclose(own, engine)

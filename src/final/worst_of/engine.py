"""Streaming Monte Carlo for the worst-of note, with or without the learned hedge.

Like the one-stock engine it steps a batch of paths through time, uses antithetic
pairs and a control on the final prices, and adds batches until a target 95%
half-width, a deadline or a path cap stops it. Performance is held in logs, so no
exponential is taken on each step.
"""

import time
from typing import Any, Callable

import numpy as np

from ..fast_engine import (
    CONFIDENCE_Z,
    MAX_FAST_PATHS,
    MIN_TARGET_BATCHES,
    PricingCancelledError,
)
from .network import Hedge, HedgeNetwork
from .note import WorstOfNote

WORST_OF_ENGINE_VERSION = "worst-of-mc-v1"
# Every batch is this size. With 10 stocks, 16,384 paths no longer fit in a desktop
# core's cache and each one takes about twice as long.
BATCH_PATHS = 8192

Draw = Callable[[int, int], np.ndarray]  # (stocks, paths) -> standard normals


def mirrored(
    rng: np.random.Generator, cancelled: Callable[[], bool] | None = None
) -> Draw:
    """Draws whose second half is the first half negated.

    The simulation asks once per time step, so checking ``cancelled`` here stops a
    batch midway.
    """

    def draw(n_stocks: int, n_paths: int) -> np.ndarray:
        if cancelled is not None and cancelled():
            raise PricingCancelledError
        half = rng.standard_normal((n_stocks, n_paths // 2))
        return np.concatenate([half, -half], axis=1)

    return draw


def simulate(
    note: WorstOfNote, draw: Draw, n_paths: int, hedge: Hedge | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each path's discounted payoff, its stocks' final values, and the hedge's gain.

    The final values are discounted growth less 1, shaped (stock, path). They and
    the gain have mean zero. Without a hedge the gain is zero.
    """
    number_at = {step: i for i, step in enumerate(note.observation_steps)}
    trade_at = {step: i for i, step in enumerate(hedge.steps)} if hedge else {}
    drift, vols = note.log_drift[:, None], note.vols[:, None]
    root_dt = np.sqrt(note.dt)

    x = np.zeros((note.n_stocks, n_paths))
    worst = np.zeros(n_paths)
    knocked_in = np.zeros(n_paths, dtype=bool)
    active = np.ones(n_paths, dtype=bool)
    missed = np.zeros(n_paths, dtype=np.int64)
    payoffs, gains = np.zeros(n_paths), np.zeros(n_paths)
    held = None

    last = len(note.dt)
    for step in range(last + 1):
        if step:
            z = draw(note.n_stocks, n_paths)
            if note.n_stocks > 1:
                z = note.cholesky @ z
            x += drift * note.dt[step - 1] + vols * (root_dt[step - 1] * z)
            worst = x.min(axis=0)
            knocked_in |= worst <= note.log_knock_in

        number = number_at.get(step)
        if number is not None:
            discount = note.discounts[number]
            coupon = note.coupon_rate * (missed + 1)
            due = worst >= note.log_coupon
            payoffs += (active & due) * discount * coupon
            called = active & (worst >= note.log_autocall)
            payoffs += called * discount
            # A called path's last period still counts, so ``held`` keeps who was
            # active when the period began.
            active = active & ~called
            if note.memory_coupon:
                missed = np.where(due, 0, missed + 1)

        trade = trade_at.get(step)
        if held is not None and (trade is not None or step == last):
            since, state, x_then, was_active = held
            span = note.times[step] - note.times[hedge.steps[since]]
            move = x - x_then - drift * span
            gains += was_active * hedge.gain(since, state, move)
        if trade is not None:
            state = hedge.observe(x, worst, knocked_in, missed)
            held = (trade, state, x.copy(), active)

    loss = knocked_in & (worst < 0)
    principal = np.where(loss, np.exp(np.minimum(worst, 0.0)), 1.0)
    payoffs += active * principal * note.discounts[-1]
    final = np.expm1(x - (note.rate - note.dividends)[:, None] * note.times[-1])
    return payoffs, final, gains


def price_worst_of(
    note: WorstOfNote,
    *,
    seed: int,
    half_width: float | None,
    deadline_ms: float | None,
    network: HedgeNetwork | None = None,
    max_paths: int = MAX_FAST_PATHS,
    clock: Callable[[], float] = time.perf_counter,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Price until the 95% half-width meets ``half_width``, or time or paths run out.

    With a ``network`` its hedge's gain is subtracted from every payoff. The same
    paths then also say how noisy the plain estimate is, and ``plain_paths`` is how
    many paths it would need to reach the same error.

    The first batch always runs, the target can stop a run from the second batch
    on, and a batch does not start if it is predicted to overrun ``deadline_ms``.
    """
    started = clock()
    hedge = network.hedge_for(note) if network else None
    draw = mirrored(np.random.Generator(np.random.PCG64(seed)), cancelled)

    # The estimate, then the plain one if they differ. The final-price coefficients
    # are fitted on the first batch and then kept: fitting them on every batch
    # would bias each one, and more batches would not average that away.
    coefficients = None
    sums = squares = 0.0
    batches = count = 0
    while True:
        payoffs, final, gains = simulate(note, draw, BATCH_PATHS, hedge)
        samples = _pair_means(
            np.stack([payoffs - gains, payoffs] if hedge else [payoffs])
        )
        controls = _pair_means(final)
        if coefficients is None:
            coefficients = _control_coefficients(samples, controls)
        samples = samples - coefficients @ controls
        sums = sums + samples.sum(axis=1)
        squares = squares + (samples**2).sum(axis=1)
        batches += 1
        count += samples.shape[1]

        # Payoffs are near 1 and paths at most a few million, so the plain sum of
        # squares keeps far more digits than the error bar needs.
        means = sums / count
        variances = np.maximum(squares / count - means**2, 0.0) * count / (count - 1)
        standard_error = float(np.sqrt(variances[0] / count))
        achieved = CONFIDENCE_Z * standard_error
        n_paths = batches * BATCH_PATHS
        if (
            half_width is not None
            and batches >= MIN_TARGET_BATCHES
            and achieved <= half_width
        ):
            stopped_by = "target"
            break
        if n_paths + BATCH_PATHS > max_paths:
            stopped_by = "path_cap"
            break
        if deadline_ms is not None:
            elapsed_ms = (clock() - started) * 1000.0
            if elapsed_ms * (batches + 1) / batches > deadline_ms:
                stopped_by = "deadline"
                break

    price = float(means[0])
    plain_paths = None
    if hedge and variances[0] > 0:
        plain_paths = int(round(n_paths * variances[1] / variances[0]))
    return {
        "price": price,
        "standard_error": standard_error,
        "confidence_interval": [price - achieved, price + achieved],
        "achieved_half_width": achieved,
        "target_half_width": half_width,
        "target_met": stopped_by == "target",
        "stopped_by": stopped_by,
        "n_paths": n_paths,
        "batches": batches,
        "plain_paths": plain_paths,
        "elapsed_ms": (clock() - started) * 1000.0,
        "seed": seed,
        "engine_version": WORST_OF_ENGINE_VERSION,
    }


def _pair_means(values: np.ndarray) -> np.ndarray:
    half = values.shape[1] // 2
    return (values[:, :half] + values[:, half:]) / 2


def _control_coefficients(samples: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """The best multiple of each control for each row of samples."""
    centred = controls - controls.mean(axis=1, keepdims=True)
    return np.linalg.solve(centred @ centred.T, centred @ samples.T).T

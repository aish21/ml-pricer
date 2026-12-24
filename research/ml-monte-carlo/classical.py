"""Classical ways to price the worst-of note: what a network has to beat.

Each estimator returns independent, equally weighted samples of the price, so
the caller can take their mean and variance without knowing the method.
"""

from dataclasses import replace

import numpy as np
from scipy.sparse import csr_matrix

from worst_of import (
    BinnedHedge,
    Draw,
    Hedge,
    LogBinnedHedge,
    RandomSource,
    Simulation,
    SobolSource,
    SurvivalSource,
    WorstOfNote,
    log_moves,
    simulate,
)

PILOT_PATHS = 65_536
FIT_SWEEPS = 2
# Prior variance of the money held per unit of notional.
EXPOSURE_VARIANCE = 0.25


def generator(seed) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed))


def mirrored(rng: np.random.Generator) -> Draw:
    def draw(n_assets: int, n_paths: int) -> np.ndarray:
        half = rng.standard_normal((n_assets, n_paths // 2))
        return np.concatenate([half, -half], axis=1)

    return draw


def pair_means(values: np.ndarray) -> np.ndarray:
    half = values.shape[-1] // 2
    return (values[..., :half] + values[..., half:]) / 2


def remove_controls(samples: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """Subtract the best multiple of each control. Every control has mean zero."""
    centred = controls - controls.mean(axis=1, keepdims=True)
    beta = np.linalg.solve(centred @ centred.T, centred @ samples)
    return samples - beta @ controls


def terminal_control(
    note: WorstOfNote, n_paths: int, seed, drop_called: bool = False
) -> np.ndarray:
    """Today's engine, extended to several assets."""
    source = RandomSource(note, n_paths, mirrored(generator(seed)))
    run = simulate(note, source, n_paths, drop_called=drop_called)
    return remove_controls(pair_means(run.payoffs), pair_means(run.terminal))


def regression_hedge(
    note: WorstOfNote, n_paths: int, seed, hedge: Hedge, drop_called: bool = False
) -> np.ndarray:
    source = RandomSource(note, n_paths, mirrored(generator(seed)))
    run = simulate(note, source, n_paths, hedge, drop_called)
    return remove_controls(pair_means(run.payoffs - run.gain), pair_means(run.terminal))


def survival(note: WorstOfNote, n_paths: int, seed) -> np.ndarray:
    source = SurvivalSource(note, n_paths, mirrored(generator(seed)))
    return pair_means(simulate(note, source, n_paths).payoffs)


def sobol(
    note: WorstOfNote, n_paths: int, seed, parts: int, replicates: int = 2
) -> np.ndarray:
    """One sample per independently scrambled point set."""
    rng = generator(seed)
    each = n_paths // replicates
    stops = (*split_periods(note, parts)[1:], len(note.dt))
    means = []
    for _ in range(replicates):
        source = SobolSource(
            note, each, lambda d, n: rng.standard_normal((d, n)), stops, rng
        )
        means.append(simulate(note, source, each).payoffs.mean())
    return np.array(means)


def split_periods(note: WorstOfNote, parts: int) -> tuple[int, ...]:
    """Step 0 and the dates that split each observation period into ``parts``."""
    stops = [0, *note.observation_steps]
    dates = {
        int(round(step))
        for start, end in zip(stops[:-1], stops[1:])
        for step in np.linspace(start, end, parts + 1)
    }
    return tuple(sorted(dates - {len(note.dt)}))


def blank_hedge(note: WorstOfNote, parts: int, n_bins: int, form: str) -> BinnedHedge:
    """An unfitted hedge that trades returns, log moves, or their squares as well."""
    low = note.log_knock_in - 0.1
    high = float(note.log_autocall[0]) + 0.2
    steps = split_periods(note, parts)
    grid = (steps, low, (high - low) / n_bins, n_bins, None)
    if form == "return":
        return BinnedHedge(*grid)
    return LogBinnedHedge(*grid, *log_moves(note, steps), squares=form == "square")


def fit_hedge(
    note: WorstOfNote, seed, parts: int, n_bins: int, form: str = "return"
) -> BinnedHedge:
    """Regress the payoff on each date's asset returns, bin by bin.

    Assets share coefficients, so the number to fit does not grow with the
    basket. Each date is fitted to what the other dates leave unexplained.
    ``form`` is "return", "log" or "square"; see ``blank_hedge``.
    Squares start at zero, for ``refit_hedge`` to fill in. These few paths would
    give them mostly noise, which the refit would then carry between dates.
    """
    blank = blank_hedge(note, parts, n_bins, "log" if form == "square" else form)
    rng = generator(seed)
    source = RandomSource(note, PILOT_PATHS, lambda d, n: rng.standard_normal((d, n)))
    run = simulate(note, source, PILOT_PATHS, blank)

    residual = run.payoffs - run.payoffs.mean()
    exposure = np.zeros((len(blank.steps), blank.n_columns))
    designs = designs_of(run, blank)
    for _ in range(FIT_SWEEPS):
        for date in range(len(designs) - 1, -1, -1):
            design = designs[date]
            residual += design @ exposure[date]
            gram = (design.T @ design).toarray().astype(np.float64)
            gram[np.diag_indices_from(gram)] += residual.var() / EXPOSURE_VARIANCE
            exposure[date] = np.linalg.solve(gram, design.T @ residual)
            residual -= design @ exposure[date]
    if form == "square":
        exposure = np.concatenate([exposure, np.zeros_like(exposure)], axis=1)
        blank = blank_hedge(note, parts, n_bins, form)
    return replace(blank, exposure=exposure)


def designs_of(run: Simulation, hedge: BinnedHedge) -> list[csr_matrix]:
    """For each date, every path's asset return summed within each bin.

    With squares, each group's term follows in its own column.
    """
    designs = []
    for trade, (cells, returns) in enumerate(run.trades):
        if hedge.n_columns > hedge.n_cells:
            _, squares = hedge.group_terms(trade, cells, returns)
            squares *= returns[0] != 0  # A called path's moves are recorded as 0.
            groups = np.arange(len(squares))[:, None]
            columns = cells[0] // len(groups) * len(groups) + groups + hedge.n_cells
            cells = np.concatenate([cells, columns])
            returns = np.concatenate([returns, squares])
        n_entries, n_paths = returns.shape
        starts = np.arange(n_paths + 1) * n_entries
        entries = (returns.T.ravel(), cells.T.ravel(), starts)
        designs.append(csr_matrix(entries, shape=(n_paths, hedge.n_columns)))
    return designs


def refit_hedge(
    note: WorstOfNote, hedge: BinnedHedge, seed, chunks: int
) -> BinnedHedge:
    """Fit the same hedge again on far more paths, streamed in chunks.

    Dates are fitted together, each to what the first fit leaves unexplained on
    the others. That is enough because returns on different dates are
    uncorrelated.
    """
    return solve_hedge(hedge, *normal_equations(note, hedge, seed, chunks))


def normal_equations(note: WorstOfNote, hedge: BinnedHedge, seed, chunks: int):
    """Each date's regression, with its ridge, summed over all the paths."""
    blank = replace(hedge, exposure=None)
    rng = generator(seed)
    source = RandomSource(note, PILOT_PATHS, lambda d, n: rng.standard_normal((d, n)))
    n_dates, n_cells = hedge.exposure.shape
    grams = np.zeros((n_dates, n_cells, n_cells))
    targets = np.zeros((n_dates, n_cells))
    noise = 0.0
    for _ in range(chunks):
        run = simulate(note, source, PILOT_PATHS, blank)
        designs = designs_of(run, blank)
        residual = run.payoffs - sum(x @ e for x, e in zip(designs, hedge.exposure))
        residual -= residual.mean()
        noise += residual.var() / chunks
        for date, design in enumerate(designs):
            gram = (design.T @ design).toarray().astype(np.float64)
            grams[date] += gram
            targets[date] += design.T @ residual + gram @ hedge.exposure[date]
    return grams + np.eye(n_cells) * noise / EXPOSURE_VARIANCE, targets


def solve_hedge(hedge: BinnedHedge, grams, targets) -> BinnedHedge:
    """The hedge these equations give, using only the columns it has.

    A hedge without squares has the first columns of one with them, so one pass
    over the paths fits both if the first fit's squares are zero.
    """
    n = hedge.n_columns
    exposure = np.linalg.solve(grams[:, :n, :n], targets[:, :n, None])[..., 0]
    return replace(hedge, exposure=exposure)

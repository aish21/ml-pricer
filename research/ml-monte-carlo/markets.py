"""The worst-of note in richer markets: M0. See stages/m0-realistic-markets.md.

Each pair of stocks has its own correlation, each day its own volatility, and a
volatility may rise when its stock falls (skew):

    volatility = schedule(day) x clip(1 - skew x log(price / start), 0.5, 2)

It is set again every day. The hedges are the simple market's. What changes is how a
squared move's expected value is worked out, so that they still gain nothing on average.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq, root
from scipy.special import ndtr

import classical
import general_hedge
from general_hedge import Generator, hedge_steps
from network_hedge import REACHES, NetworkHedge
from run_r2 import parts_for
from run_r5 import QUICK_BINS
from worst_of import BinnedHedge, PathSource, Simulation, WorstOfNote

FACTORS = (0.5, 2.0)  # The skew cannot move a volatility further than this.
TOLD_CORRELATIONS = (0.0, 0.9)  # The page's limits.
DAYS = 252


@dataclass(frozen=True, eq=False)
class RicherNote(WorstOfNote):
    """``vols`` holds each stock's average over the year, before any skew."""

    schedule: np.ndarray  # (day, stock)
    skew: np.ndarray | None = None  # by stock

    def moving_factor(self, source: PathSource) -> "SkewFactor | None":
        """What each day's volatility is multiplied by, if it moves."""
        return None if self.skew is None else SkewFactor(self, source.n_paths)


class SkewFactor:
    def __init__(self, note: RicherNote, n_paths: int) -> None:
        self.start, self.skew = np.log(note.performance)[:, None], note.skew[:, None]
        self.value = np.ones((note.n_assets, n_paths))

    def after(self, step: int, shock: np.ndarray, x: np.ndarray) -> None:
        """Set the next day's. ``shock`` is the day's move for a volatility of 1."""
        factor = 1 - self.skew * (x - self.start)
        np.maximum(factor, FACTORS[0], out=factor)
        np.minimum(factor, FACTORS[1], out=factor)
        self.value = factor


def richer(note: WorstOfNote, correlation, schedule=None, skew=None) -> RicherNote:
    if schedule is None:
        schedule = np.repeat(note.vols[None], len(note.dt), axis=0)
    vols = np.sqrt(note.dt @ schedule**2 / note.dt.sum())
    terms = (note.contract, note.performance, note.rate, note.dividends)
    return RicherNote(*terms, vols, correlation, schedule, skew)


def simple_twin(note: WorstOfNote) -> WorstOfNote:
    """The note as the page prices it, with the average correlation of all pairs."""
    n = note.n_assets
    average = note.correlation[np.triu_indices(n, 1)].mean() if n > 1 else 0.0
    rho = float(np.clip(average, *TOLD_CORRELATIONS))
    equal = np.full((n, n), rho) + (1 - rho) * np.eye(n)
    terms = (note.contract, note.performance, note.rate, note.dividends, note.vols)
    return WorstOfNote(*terms, equal)


def day_vols(knots, vols) -> np.ndarray:
    """Each day's volatility, so that every quoted maturity gets its own back. A
    maturity with more total variance than a later one is left out."""
    kept: list[tuple[int, float]] = []
    for knot, vol in reversed(list(zip(knots, vols))):
        total = vol**2 * knot
        if not kept or total < kept[-1][1]:
            kept.append((round(knot * DAYS), total))
    days, start, before = np.empty(DAYS), 0, 0.0
    for end, total in reversed(kept):
        days[start:end] = np.sqrt((total - before) * DAYS / (end - start))
        start, before = end, total
    return days


@dataclass
class Period:
    """What the stocks did between two hedge dates, less what was expected."""

    move: np.ndarray  # (stock, path)
    # The move without the factor, and the factor on the first date. Together they
    # are the move if the factor had stayed as it was.
    unskewed: np.ndarray
    factor: np.ndarray | None


@dataclass(frozen=True)
class KnownSquares:
    """Squared basket moves less their exact expected value."""

    roots: np.ndarray  # (date, stock, stock): root' root is the moves' covariance
    deviations: np.ndarray  # (date, stock)

    @classmethod
    def of(cls, note: RicherNote, steps) -> "KnownSquares":
        covariances = [
            np.einsum("s,si,sj->ij", note.dt[a:b], *[note.schedule[a:b]] * 2)
            * note.correlation
            for a, b in zip(steps, (*steps[1:], len(note.dt)))
        ]
        roots = np.linalg.cholesky(np.array(covariances)).transpose(0, 2, 1)
        deviations = np.sqrt(np.einsum("dii->di", np.array(covariances)))
        return cls(np.ascontiguousarray(roots, dtype=np.float32), deviations)

    def excess(self, trade: int, weight, basket, period: Period) -> np.ndarray:
        """``basket`` is the move of ``weight``, which was chosen on the first date."""
        if period.factor is not None:
            weight = weight * period.factor
            basket = np.einsum("in,in->n", weight, period.unskewed)
        spread = self.roots[trade] @ weight
        return basket**2 - np.einsum("in,in->n", spread, spread)


@dataclass(frozen=True)
class RicherNetworkHedge(NetworkHedge):
    """``network_hedge.LogHedge`` with the exact squares of a richer market."""

    squares: KnownSquares | None = None

    def gain(self, trade: int, state: np.ndarray, period: Period) -> np.ndarray:
        value, scale = self.coefficients(trade, state), self.assets[trade]
        ramps = state[: scale.size].reshape(*scale.shape, -1)
        total = np.zeros(state.shape[1])
        for k, (a, ramp) in enumerate(zip(scale, ramps)):
            weight = a[:, None] * ramp
            basket = np.einsum("in,in->n", weight, period.move)
            total += value[k] * basket
            total += value[len(scale) + k] * self.squares.excess(
                trade, weight, basket, period
            )
        return total


@dataclass(frozen=True)
class QuickHedge(BinnedHedge):
    """``worst_of.LogBinnedHedge`` with the exact squares of a richer market."""

    known: KnownSquares
    squares: bool

    @property
    def n_columns(self) -> int:
        return self.n_cells * (1 + self.squares)

    def square_terms(self, trade: int, state, period: Period) -> np.ndarray:
        groups = len(self.GAPS) + 1
        terms = []
        for number in range(groups):
            weight = (state % groups == number).astype(np.float32)
            basket = np.einsum("in,in->n", weight, period.move)
            terms.append(self.known.excess(trade, weight, basket, period))
        # Divided by a typical move, so that the ridge suits both kinds of term.
        return np.stack(terms) / self.known.deviations[trade].mean().astype(np.float32)

    def design(self, trade: int, state, period: Period) -> tuple:
        """The columns each path touches, and what stands in them: (entry, path)."""
        if not self.squares:
            return state, period.move
        groups = len(self.GAPS) + 1
        numbers = np.arange(groups)[:, None]
        columns = state[0] // groups * groups + numbers + self.n_cells
        terms = self.square_terms(trade, state, period)
        return np.concatenate([state, columns]), np.concatenate([period.move, terms])

    def gain(self, trade: int, state, period: Period) -> np.ndarray:
        columns, values = self.design(trade, state, period)
        return np.einsum("in,in->n", self.exposure[trade].take(columns), values)


def simulate(
    note: RicherNote, source: PathSource, n_paths: int, hedge=None
) -> Simulation:
    """``worst_of.simulate`` for a richer market. Settlement repeats that code, which
    stays as it was for the earlier results; a test holds the two equal."""
    contract = note.contract
    number_at = {step: i for i, step in enumerate(note.observation_steps)}
    trade_at = {step: i for i, step in enumerate(hedge.steps)} if hedge else {}
    fitted = hedge is not None and hedge.fitted
    gain = np.zeros(n_paths) if fitted else None
    trades: list | None = [] if hedge is not None and not fitted else None
    carry = (note.rate - note.dividends)[:, None]
    moving = note.moving_factor(source)

    x = np.repeat(np.log(note.performance)[:, None], n_paths, axis=1)
    start = x[:, :1].copy()
    worst = x.min(axis=0)
    knocked_in = contract.prior_knock_in_breached | source.knocks_in(0, worst)
    weight = np.ones(n_paths)
    missed = np.full(n_paths, contract.unpaid_coupon_count, dtype=np.int64)
    payoffs = np.zeros(n_paths)
    held = None
    # Since the last hedge date. Without a factor every move but its drift is unskewed.
    drifted, moved = np.zeros_like(start), np.zeros_like(x)
    unskewed = np.zeros_like(x)

    last = len(note.dt)
    for step in range(last + 1):
        if step:
            dt, vol = note.dt[step - 1], note.schedule[step - 1][:, None]
            shock = source.increment(step - 1, x)
            move = vol * shock
            if moving is not None:
                if hedge is not None:
                    unskewed += move
                move *= moving.value
                if hedge is not None:
                    moved += move
                x += carry * dt - (vol * moving.value) ** 2 * (dt / 2) + move
                moving.after(step - 1, shock, x)
            else:
                drift = (carry - vol**2 / 2) * dt
                drifted += drift
                x += drift + move
            worst = x[0].copy() if len(x) == 1 else x.min(axis=0)
            knocked_in |= source.knocks_in(step, worst)
        number = number_at.get(step)
        if number is not None:
            discount = note.discounts[number]
            coupon = contract.coupon_rate * (missed + 1)
            called = weight * source.called_share(number, worst)
            payoffs += called * discount * (1 + coupon)
            weight = weight - called
            due = source.coupon_due(number, worst)
            payoffs += weight * due * discount * coupon
            if contract.memory_coupon:
                missed = np.where(due, 0, missed + 1)
        if held is not None and (step in trade_at or step == last):
            trade, state, x_then, factor_then, alive = held
            if moving is not None:
                period = Period(
                    moved.astype(np.float32), unskewed.astype(np.float32), factor_then
                )
            else:
                move = (x - x_then - drifted).astype(np.float32)
                period = Period(move, move, None)
            if fitted:
                gain += alive * hedge.gain(trade, state, period)
            else:
                columns, values = hedge.design(trade, state, period)
                trades.append((columns, (values * alive).astype(np.float32)))
        if step in trade_at:
            state = hedge.observe(x, worst, knocked_in, missed)
            then = None if moving is None else moving.value.astype(np.float32)
            held = (trade_at[step], state, x.copy(), then, weight)
            drifted[:], moved[:], unskewed[:] = 0, 0, 0

    loss = knocked_in & (worst < 0)
    principal = np.where(loss, np.exp(np.minimum(worst, 0.0)), 1.0)
    payoffs += weight * principal * note.discounts[-1]
    terminal = np.expm1(x - start - carry * note.times[-1])
    return Simulation(payoffs, terminal, gain, trades)


def told(note: RicherNote, steps) -> tuple[np.ndarray, np.ndarray]:
    """What the generator reads: the average correlation, and on each date the
    volatility scheduled for the rest of the note's life."""
    shared, own = general_hedge.features(simple_twin(note), steps)
    left = remaining_vols(note, steps)
    sizes = np.stack([left.mean(axis=1), left.max(axis=1), left.min(axis=1)], axis=1)
    shared[:, 9:12] = sizes * 10 - 3  # The places ``features`` gives them.
    own[:, :, 9:12] = shared[:, None, 9:12]
    own[:, :, general_hedge.N_SHARED] = left * 10 - 3
    ratio = left / left.mean(axis=1, keepdims=True)
    own[:, :, general_hedge.N_SHARED + 1] = ratio * 3 - 3
    return shared, own


def remaining_vols(note: RicherNote, steps) -> np.ndarray:
    """(date, stock)"""
    variance = (note.dt[:, None] * note.schedule**2)[::-1].cumsum(axis=0)[::-1]
    left = note.times[-1] - note.times[list(steps)]
    return np.sqrt(variance[list(steps)] / left[:, None])


def network_hedge(network: Generator, note: RicherNote) -> RicherNetworkHedge:
    """``Generator.hedge_for`` in a richer market. Nothing is trained again."""
    steps = hedge_steps(note)
    layers, scale = general_hedge.generate(
        network.weights, network.version, *told(note, steps), np.concatenate
    )
    # Training measured squares in units of a typical move of the volatility told.
    spans = np.diff(note.times[[*steps, len(note.dt)]])
    unit = np.sqrt(spans) * remaining_vols(note, steps).mean(axis=1)
    layers[-1] = layers[-1].copy()
    layers[-1][:, len(REACHES) :] /= unit[:, None, None]
    layers = tuple(np.ascontiguousarray(w, dtype=np.float32) for w in layers)
    scale = np.ascontiguousarray(scale, dtype=np.float32)
    return RicherNetworkHedge(steps, layers, scale, KnownSquares.of(note, steps))


def fit_quick(note: RicherNote, seed, form: str, dates: int, paths: int) -> QuickHedge:
    """``run_r5.fit_quick`` in a richer market: the same grid, ridge and sweeps."""
    steps = classical.split_periods(note, parts_for(note, dates))
    low = note.log_knock_in - 0.1
    width = (float(note.log_autocall[0]) + 0.2 - low) / QUICK_BINS
    known = KnownSquares.of(note, steps)
    blank = QuickHedge(steps, low, width, QUICK_BINS, None, known, squares=False)
    rng = classical.generator(seed)
    payoffs, designs = recorded(note, rng, blank, paths)
    residual = payoffs - payoffs.mean()
    exposure = np.zeros((len(steps), blank.n_columns))
    for _ in range(classical.FIT_SWEEPS):
        for date in range(len(designs) - 1, -1, -1):
            design = designs[date]
            residual += design @ exposure[date]
            gram = (design.T @ design).toarray().astype(np.float64)
            ridge = residual.var() / classical.EXPOSURE_VARIANCE
            gram[np.diag_indices_from(gram)] += ridge
            exposure[date] = np.linalg.solve(gram, design.T @ residual)
            residual -= design @ exposure[date]
    if form == "log":
        return replace(blank, exposure=exposure)
    exposure = np.concatenate([exposure, np.zeros_like(exposure)], axis=1)
    hedge = replace(blank, exposure=exposure, squares=True)
    return refitted(note, hedge, [*seed, 1], chunks=2, paths=paths)


def recorded(note: RicherNote, rng, blank: QuickHedge, paths: int):
    """Payoffs on unpaired paths, and each date's regressors as a sparse matrix."""
    source = classical.RandomSource(
        note, paths, lambda d, n: rng.standard_normal((d, n))
    )
    run = simulate(note, source, paths, blank)
    designs = []
    for columns, values in run.trades:
        starts = np.arange(paths + 1) * len(values)
        entries = (values.T.ravel(), columns.T.ravel(), starts)
        shape = (paths, blank.n_columns)
        designs.append(classical.csr_matrix(entries, shape=shape))
    return run.payoffs, designs


def refitted(note, hedge: QuickHedge, seed, chunks: int, paths: int) -> QuickHedge:
    """``classical.refit_hedge``: all dates at once, on new paths."""
    blank, rng = replace(hedge, exposure=None), classical.generator(seed)
    dates, columns = hedge.exposure.shape
    grams, targets = np.zeros((dates, columns, columns)), np.zeros((dates, columns))
    noise = 0.0
    for _ in range(chunks):
        payoffs, designs = recorded(note, rng, blank, paths)
        residual = payoffs - sum(x @ e for x, e in zip(designs, hedge.exposure))
        residual -= residual.mean()
        noise += residual.var() / chunks
        for date, design in enumerate(designs):
            gram = (design.T @ design).toarray().astype(np.float64)
            grams[date] += gram
            targets[date] += design.T @ residual + gram @ hedge.exposure[date]
    ridge = np.eye(columns) * noise / classical.EXPOSURE_VARIANCE
    return classical.solve_hedge(hedge, grams + ridge, targets)


def put_value(spot, strike, rate, dividend, vol, years=1.0) -> np.ndarray:
    """Black-Scholes."""
    spread = vol * np.sqrt(years)
    high = (np.log(spot / strike) + (rate - dividend) * years) / spread + spread / 2
    held = spot * np.exp(-dividend * years) * ndtr(-high)
    return strike * np.exp(-rate * years) * ndtr(spread - high) - held


def implied_volatility(price, strike, rate, dividend) -> float:
    """Of a one-year put, with today's price at 1."""
    return brentq(
        lambda vol: float(put_value(1.0, strike, rate, dividend, vol)) - price, 0.01, 5
    )


def option_vols(schedule, skew, rate, dividend, strikes) -> np.ndarray:
    """The one-year volatilities that one stock's options have in this market, from
    the exact day-by-day transitions."""
    dt = 1 / DAYS
    step = FACTORS[0] * schedule.min() * np.sqrt(dt)
    reach = 12 * np.sqrt(dt * np.sum(schedule**2))
    x = np.arange(-round(reach / step), round(reach / step) + 1) * step
    factor = np.clip(1 - skew * x, *FACTORS)
    values = np.stack(
        [
            put_value(np.exp(x), strike, rate, dividend, factor * schedule[-1], dt)
            for strike in strikes
        ],
        axis=1,
    )
    kernels: dict[float, np.ndarray] = {}
    for vol in schedule[-2::-1]:
        if vol not in kernels:
            own = (factor * vol)[:, None] * np.sqrt(dt)
            mean = x[:, None] + (rate - dividend) * dt - own**2 / 2
            density = np.exp(-(((x - mean) / own) ** 2) / 2)
            kernels[vol] = density * step / (own * np.sqrt(2 * np.pi))
        values = np.exp(-rate * dt) * kernels[vol] @ values
    return np.array(
        [
            implied_volatility(value, strike, rate, dividend)
            for value, strike in zip(values[len(x) // 2], strikes)
        ]
    )


def calibrate(shape, at_90: float, at_100: float, rate: float, dividend: float):
    """The schedule, in proportion to ``shape``, and the skew that give one-year
    options at 90% and 100% of today's price these volatilities."""
    shape = np.asarray(shape, dtype=float) / np.sqrt(np.mean(np.square(shape)))

    def gap(guess):
        level, skew = guess
        found = option_vols(shape * level, skew, rate, dividend, (0.9, 1.0))
        return found - (at_90, at_100)

    # A skew in the market shows up about half as steep in option volatilities.
    slope = 2 * (at_90 - at_100) / -np.log(0.9) / at_100
    found = root(gap, (at_100, slope), tol=1e-6)
    if not found.success:
        raise ValueError(f"No market gives {at_90} and {at_100}: {found.message}")
    return shape * found.x[0], float(found.x[1])

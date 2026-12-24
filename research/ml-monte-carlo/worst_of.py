"""Testbed B: a worst-of Phoenix on correlated assets, streamed through time.

The contract terms are those of the one-asset note, applied to the worst
performance ``min_i S_i / reference_i``. Each asset follows GBM with a constant
volatility. Performance is held in logs, so no exponential is taken per step.
"""

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from src.final.phoenix_contract import PhoenixSingleV3Contract
from src.final.reference_pricer import phoenix_time_grid
from src.final.time_grid import locate_event_indices

Draw = Callable[[int, int], np.ndarray]  # (assets, paths) -> standard normals


@dataclass(frozen=True, eq=False)
class WorstOfNote:
    """Contract terms, a flat market, and the arrays every simulation needs."""

    contract: PhoenixSingleV3Contract
    performance: np.ndarray  # today's S / reference, per asset
    rate: float
    dividends: np.ndarray
    vols: np.ndarray
    correlation: np.ndarray

    def __post_init__(self) -> None:
        contract = self.contract
        times = phoenix_time_grid(contract)
        observations = np.asarray(contract.observation_times_years)
        derived = {
            "times": times,
            "dt": np.diff(times),
            "observation_steps": tuple(
                locate_event_indices(times, observations, label="observation")
            ),
            "discounts": np.exp(-self.rate * observations),
            "log_drift": self.rate - self.dividends - self.vols**2 / 2,
            "cholesky": np.linalg.cholesky(self.correlation),
            "log_autocall": np.log(contract.autocall_barrier_fracs),
            "log_coupon": float(np.log(contract.coupon_barrier_frac)),
            "log_knock_in": float(np.log(contract.knock_in_frac)),
        }
        for name, value in derived.items():
            object.__setattr__(self, name, value)

    @property
    def n_assets(self) -> int:
        return len(self.vols)


def sample_note(rng: np.random.Generator, max_assets: int = 10):
    """One random new issue. Returns a builder, so asset counts share a contract."""
    n_observations = int(rng.choice([4, 6, 12]))
    contract = PhoenixSingleV3Contract(
        reference_level=1.0,
        maturity_years=1.0,
        observation_times_years=tuple(
            np.arange(1, n_observations + 1) / n_observations
        ),
        autocall_barrier_fracs=(float(rng.uniform(0.95, 1.05)),) * n_observations,
        coupon_barrier_frac=float(rng.uniform(0.65, 0.85)),
        coupon_rate=float(rng.uniform(0.01, 0.03)),
        knock_in_frac=float(rng.uniform(0.5, 0.65)),
        prior_knock_in_breached=False,
        memory_coupon=bool(rng.integers(2)),
    )
    rate = float(rng.uniform(0.0, 0.05))
    dividends = rng.uniform(0.0, 0.03, max_assets)
    vols = rng.uniform(0.15, 0.4, max_assets)
    rho = float(rng.uniform(0.2, 0.8))

    def with_assets(n: int) -> WorstOfNote:
        correlation = np.full((n, n), rho) + (1 - rho) * np.eye(n)
        return WorstOfNote(
            contract, np.ones(n), rate, dividends[:n], vols[:n], correlation
        )

    return with_assets


class PathSource(Protocol):
    """Correlated Brownian increments, one grid step at a time."""

    def increment(self, step: int, x: np.ndarray) -> np.ndarray: ...

    def called_share(self, number: int, worst: np.ndarray) -> np.ndarray:
        """The share of each path called at an observation: 0 or 1 if simulated."""
        ...


class RandomSource:
    """Independent draws for every step, as the engine does."""

    def __init__(self, note: WorstOfNote, n_paths: int, draw: Draw) -> None:
        self.note, self.n_paths, self.draw = note, n_paths, draw
        self.root_dt = np.sqrt(note.dt)

    def increment(self, step: int, x: np.ndarray) -> np.ndarray:
        z = self.draw(self.note.n_assets, x.shape[1])
        if self.note.n_assets > 1:
            z = self.note.cholesky @ z
        return self.root_dt[step] * z

    def called_share(self, number: int, worst: np.ndarray) -> np.ndarray:
        return worst >= self.note.log_autocall[number]


class BridgedSource(RandomSource):
    """Moves to each stop chosen first, then filled in with a Brownian bridge."""

    def __init__(
        self, note: WorstOfNote, n_paths: int, draw: Draw, stops: tuple[int, ...]
    ) -> None:
        super().__init__(note, n_paths, draw)
        self.next_stop = {start: end for start, end in zip((0, *stops[:-1]), stops)}
        self.interval = -1

    def move_to_stop(self, start: int, end: int, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def increment(self, step: int, x: np.ndarray) -> np.ndarray:
        if step in self.next_stop:
            self.end = self.next_stop[step]
            self.interval += 1
            self.left = self.move_to_stop(step, self.end, x)
        times = self.note.times
        share = self.note.dt[step] / (times[self.end] - times[step])
        move = share * self.left
        if step + 1 < self.end:
            move += np.sqrt(1 - share) * super().increment(step, x)
        self.left = self.left - move
        return move


class SobolSource(BridgedSource):
    """Scrambled Sobol points choose the stops, largest variance first."""

    def __init__(self, note, n_paths, draw, stops, seed) -> None:
        super().__init__(note, n_paths, draw, stops)
        times = note.times[list(stops)]
        time_var, time_axes = np.linalg.eigh(np.minimum.outer(times, times))
        asset_var, asset_axes = np.linalg.eigh(note.correlation)
        sizes = np.outer(time_var, asset_var).ravel()
        points = qmc.Sobol(sizes.size, scramble=True, seed=seed).random(n_paths)
        z = np.empty((sizes.size, n_paths))
        z[np.argsort(-sizes)] = ndtri(np.clip(points.T, 1e-15, 1 - 1e-15))
        z *= np.sqrt(np.maximum(sizes, 0.0))[:, None]
        z = z.reshape(len(times), note.n_assets, n_paths)
        levels = np.einsum("st,ab,tbn->san", time_axes, asset_axes, z, optimize=True)
        self.moves = np.diff(levels, axis=0, prepend=0.0)

    def move_to_stop(self, start: int, end: int, x: np.ndarray) -> np.ndarray:
        return self.moves[self.interval]


class SurvivalSource(BridgedSource):
    """Every path is steered past each autocall date and carries its probability.

    The last asset's own normal is drawn given the others. If they would all let
    the note be called, it is restricted to the values that do not.
    """

    def __init__(self, note: WorstOfNote, n_paths: int, draw: Draw) -> None:
        super().__init__(note, n_paths, draw, note.observation_steps)

    def move_to_stop(self, start: int, end: int, x: np.ndarray) -> np.ndarray:
        note, lower = self.note, self.note.cholesky
        span = note.times[end] - note.times[start]
        z = self.draw(note.n_assets, self.n_paths)
        moves = np.sqrt(span) * (lower @ z)
        barrier = note.log_autocall[self.interval]
        ahead = x + note.log_drift[:, None] * span
        others_clear = np.all(
            ahead[:-1] + note.vols[:-1, None] * moves[:-1] >= barrier, axis=0
        )
        own = np.sqrt(span) * lower[-1, -1]
        rest = moves[-1] - own * z[-1]
        limit = ((barrier - ahead[-1]) / note.vols[-1] - rest) / own
        below = ndtr(limit)
        steered = ndtri(np.clip(ndtr(z[-1]) * below, 1e-300, 1 - 1e-16))
        moves[-1] = rest + own * np.where(others_clear, steered, z[-1])
        self.share = np.where(others_clear, 1 - below, 0.0)
        return moves

    def called_share(self, number: int, worst: np.ndarray) -> np.ndarray:
        return self.share


class Hedge(Protocol):
    """Decides, on a few dates, how much money to hold in each asset."""

    steps: tuple[int, ...]

    @property
    def fitted(self) -> bool:
        """An unfitted hedge only records what it would have seen."""
        ...

    def observe(
        self,
        x: np.ndarray,
        worst: np.ndarray,
        knocked_in: np.ndarray,
        missed: np.ndarray,
    ) -> np.ndarray:
        """The state on a hedge date. It must not keep a view of its inputs."""
        ...

    def money(self, trade: int, state: np.ndarray) -> np.ndarray:
        """The holding in each asset for one date, shaped (assets, paths)."""
        ...


@dataclass(frozen=True)
class BinnedHedge:
    """Money held in each asset, constant within bins of the state.

    The state is the date, whether the note has knocked in, the worst
    performance, and how far the asset sits above the worst one.
    """

    steps: tuple[int, ...]
    low: float
    width: float
    n_bins: int
    exposure: np.ndarray | None  # (date, cell)

    GAPS = (0.0, 0.05, 0.15)

    @property
    def n_cells(self) -> int:
        return 2 * self.n_bins * (len(self.GAPS) + 1)

    @property
    def n_columns(self) -> int:
        return self.n_cells

    @property
    def fitted(self) -> bool:
        return self.exposure is not None

    def money(self, trade: int, state: np.ndarray) -> np.ndarray:
        return self.exposure[trade].take(state)

    def observe(self, x, worst, knocked_in, missed) -> np.ndarray:
        bins = ((worst - self.low) / self.width).astype(np.int32)
        np.clip(bins, 0, self.n_bins - 1, out=bins)
        cell = (bins + self.n_bins * knocked_in) * (len(self.GAPS) + 1)
        if len(x) == 1:
            return cell[None]
        gap = x - worst
        return cell + sum((gap > edge).astype(np.int32) for edge in self.GAPS)


def log_moves(note: WorstOfNote, steps: tuple[int, ...]) -> tuple[np.ndarray, float]:
    """The deviation of each asset's log move from each date to the next, and the
    correlation that every pair of assets shares."""
    ends = [*steps[1:], len(note.dt)]
    spans = note.times[ends] - note.times[list(steps)]
    pairs = note.correlation[~np.eye(note.n_assets, dtype=bool)]
    if pairs.size and np.ptp(pairs) > 1e-12:
        raise ValueError("Squares need one correlation for all pairs.")
    return np.sqrt(spans)[:, None] * note.vols, float(pairs.mean()) if pairs.size else 0


@dataclass(frozen=True)
class LogBinnedHedge(BinnedHedge):
    """The same table for log moves less their drift, with squares if asked for.

    Each square is that of the summed move of one distance group, less its known
    mean. ``exposure`` holds the squares' coefficients after the holdings.
    """

    deviations: np.ndarray  # (date, asset)
    correlation: float
    squares: bool

    @property
    def n_columns(self) -> int:
        return self.n_cells * (1 + self.squares)

    def group_terms(self, trade: int, state, move) -> tuple[np.ndarray, np.ndarray]:
        """Each group's summed move, and its square less its mean: (group, path)."""
        groups = len(self.GAPS) + 1
        move, group = move.astype(np.float32), state % groups
        deviation = self.deviations[trade].astype(np.float32)
        of_asset = np.stack([deviation, deviation**2])
        moves = np.zeros((groups + 1, move.shape[1]), dtype=np.float32)
        spreads = np.zeros((groups + 1, 2, move.shape[1]), dtype=np.float32)
        moves[0], spreads[0] = move.sum(axis=0), of_asset.sum(axis=1)[:, None]
        for number in range(1, groups):  # Sums over this group and all further ones.
            beyond = (group >= number).astype(np.float32)
            np.einsum("in,in->n", beyond, move, out=moves[number])
            np.matmul(of_asset, beyond, out=spreads[number])
        moves, spreads = moves[:-1] - moves[1:], spreads[:-1] - spreads[1:]
        rho = self.correlation
        squares = moves**2 - rho * spreads[:, 0] ** 2 - (1 - rho) * spreads[:, 1]
        # Divided by a typical move, so that the ridge suits both kinds of term.
        return moves, squares / deviation.mean()

    def log_gain(self, trade: int, state, move) -> np.ndarray:
        table = self.exposure[trade]
        if not self.squares:
            return np.einsum("in,in->n", table.take(state), move)
        groups = len(self.GAPS) + 1
        # All of a path's coefficients side by side, so that one lookup finds them.
        rows = np.hstack(table.astype(np.float32).reshape(2, -1, groups))
        terms = np.concatenate(self.group_terms(trade, state, move))
        return np.einsum("ng,gn->n", rows.take(state[0] // groups, axis=0), terms)


@dataclass
class Simulation:
    payoffs: np.ndarray
    terminal: np.ndarray  # X_T / X_0 - 1 per asset, mean zero
    gain: np.ndarray | None = None
    trades: list[tuple[np.ndarray, np.ndarray]] | None = None


def simulate(
    note: WorstOfNote,
    source: PathSource,
    n_paths: int,
    hedge: Hedge | None = None,
    drop_called: bool = False,
) -> Simulation:
    """Discounted payoffs, and the hedge's gain or, if unfitted, its raw trades.

    A hedge with ``log_gain`` trades log moves less their drift, not returns.

    ``drop_called`` stops simulating an antithetic pair once both its paths are
    called. ``terminal`` is then the return up to that date. Its mean is still
    zero, because whether to stop depends only on the past. It needs mirrored
    paths from a ``RandomSource``, and a hedge that is already fitted.
    """
    contract = note.contract
    number_at = {step: i for i, step in enumerate(note.observation_steps)}
    trade_steps = set(hedge.steps) if hedge else set()
    carry = (note.rate - note.dividends)[:, None]
    vols, drift = note.vols[:, None], note.log_drift[:, None]
    fitted = hedge is not None and hedge.fitted
    gain = np.zeros(n_paths) if fitted else None
    trades: list | None = [] if hedge is not None and not fitted else None
    in_logs = hasattr(hedge, "log_gain")

    x = np.repeat(np.log(note.performance)[:, None], n_paths, axis=1)
    start = x[:, :1].copy()
    worst = x.min(axis=0)
    knocked_in = contract.prior_knock_in_breached | (worst <= note.log_knock_in)
    weight = np.ones(n_paths)
    missed = np.full(n_paths, contract.unpaid_coupon_count, dtype=np.int64)
    payoffs = np.zeros(n_paths)
    held, trade = None, 0
    index, finished = np.arange(n_paths), []

    def results(paths, step) -> tuple:
        """Where these paths belong, their payoffs, returns so far, and gains."""
        returns = np.expm1(x[:, paths] - start - carry * note.times[step])
        gains = gain[paths] if fitted else None
        return index[paths], payoffs[paths], returns, gains

    last = len(note.dt)
    for step in range(last + 1):
        if step:
            move = source.increment(step - 1, x)
            x += drift * note.dt[step - 1] + vols * move
            worst = x[0].copy() if len(x) == 1 else x.min(axis=0)
            knocked_in |= worst <= note.log_knock_in
        number = number_at.get(step)
        if number is not None:
            discount = note.discounts[number]
            coupon = contract.coupon_rate * (missed + 1)
            called = weight * source.called_share(number, worst)
            payoffs += called * discount * (1 + coupon)
            weight = weight - called
            due = worst >= note.log_coupon
            payoffs += weight * due * discount * coupon
            if contract.memory_coupon:
                missed = np.where(due, 0, missed + 1)
        if held is not None and (step in trade_steps or step == last):
            state, x_then, alive, then = held
            span = note.times[step] - note.times[then]
            if in_logs:
                returns = x - x_then - drift * span
            else:
                returns = np.expm1(x - x_then - carry * span)
            if fitted and in_logs:
                gain += alive * hedge.log_gain(trade, state, returns)
            elif fitted:
                money = hedge.money(trade, state)
                gain += alive * np.sum(money * returns, axis=0)
            else:
                trades.append((state, (returns * alive).astype(np.float32)))
            trade += 1
        if drop_called and number is not None and step < last:
            if hedge is None or step in trade_steps:
                live = (weight > 0).reshape(2, -1).any(axis=0)
                if not live.all():
                    live = np.tile(live, 2)
                    finished.append(results(~live, step))
                    index, payoffs, weight = index[live], payoffs[live], weight[live]
                    x = x.compress(
                        live, axis=1
                    )  # Indexing would change the memory order.
                    worst, missed = worst[live], missed[live]
                    knocked_in = knocked_in[live]
                    gain = gain[live] if fitted else None
        if step in trade_steps:
            state = hedge.observe(x, worst, knocked_in, missed)
            held = (state, x.copy(), weight, step)

    loss = knocked_in & (worst < 0)
    principal = np.where(loss, np.exp(np.minimum(worst, 0.0)), 1.0)
    payoffs += weight * principal * note.discounts[-1]
    finished.append(results(slice(None), last))
    if len(finished) == 1:
        return Simulation(*finished[0][1:], trades)
    order = np.argsort(np.concatenate([part[0] for part in finished]))
    payoffs, terminal, gains = (
        np.concatenate(part, axis=-1)[..., order] if part[0] is not None else None
        for part in list(zip(*finished))[1:]
    )
    return Simulation(payoffs, terminal, gains, trades)

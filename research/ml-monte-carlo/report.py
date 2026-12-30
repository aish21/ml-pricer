"""A full risk report from one simulation, with the barriers' jumps left in or smoothed
out. See stages/g1-best-without-ml.md.

Every bumped market is worked out beside the base one, from the same normals. A market
is a row: the note as it is, then each bump of ``bumps_of`` down and up.
"""

from typing import Iterable

import numpy as np
from scipy.special import ndtr, ndtri

from greeks import Bump
from worst_of import WorstOfNote

PROFILE = 0.25  # How fast a shift's daily share falls; 0 spreads it evenly.
NO_CHANCE = -8.0  # A normal is below this once in 10^15 draws.


def bumps_of(n_assets: int) -> list[Bump]:
    each = [Bump(kind, i) for kind in ("delta", "vega") for i in range(n_assets)]
    return each + [Bump("correlation")] * (n_assets > 1) + [Bump("rate")]


def shift_profile(dt: np.ndarray, power: float) -> tuple[np.ndarray, np.ndarray]:
    """A unit vector over an interval's days, and how far it has moved a path by each."""
    share = np.arange(1, len(dt) + 1.0) ** -power
    share /= np.linalg.norm(share)
    return share, np.cumsum(share * np.sqrt(dt))


def bridge_profile(dt: np.ndarray, before: int) -> tuple[np.ndarray, float]:
    """The same for a shift that is largest after ``before`` days and ends at zero."""
    share = np.sqrt(dt)
    share[:before] /= dt[:before].sum()
    share[before:] /= -dt[before:].sum()
    share /= np.linalg.norm(share)
    return share, float(np.sum(share[:before] * np.sqrt(dt[:before])))


class Paths:
    """The worst performance in every market, one day at a time.

    ``shift`` is the standard normal that moves all of a market's stocks together.
    It is gathered from the days' normals with the weights of a profile.
    """

    def __init__(self, note: WorstOfNote) -> None:
        self.note, n = note, note.n_assets
        self.bumps = bumps_of(n)
        self.markets = [note] + [m for b in self.bumps for m in b.markets(note)]
        self.start = np.log([m.performance for m in self.markets])
        self.drift = np.array([m.log_drift for m in self.markets])
        self.discounts = np.array([m.discounts for m in self.markets])[:, :, None]
        root = note.cholesky
        self.turns = [
            market.cholesky @ np.linalg.inv(root)
            for bump, pair in zip(self.bumps, self.pairs())
            if bump.kind == "correlation"
            for market in pair
        ]
        directions = [np.linalg.solve(m.cholesky, 1 / m.vols) for m in self.markets]
        # How far one unit of shift moves every log price, per root year.
        self.width = np.array([1 / np.linalg.norm(d) for d in directions])[:, None]
        units = np.array([d / np.linalg.norm(d) for d in directions])
        # A moved price leaves the shift as it is, and most paths too.
        self.delta_rows = slice(1, 1 + 2 * n)
        # Applied to correlated moves, so undo the base note's correlation.
        self.gather = np.linalg.solve(root.T, units.T).T

    def pairs(self):
        return zip(self.markets[1::2], self.markets[2::2])

    def begin(self, n_paths: int) -> None:
        n = self.note.n_assets
        self.brownian = np.zeros((n, n_paths))
        self.turned = [np.zeros((n, n_paths)) for _ in self.turns]
        self.worst = np.empty((len(self.markets), n_paths))
        self.others = np.empty((n, n_paths))

    def advance(self, move: np.ndarray, now: float) -> np.ndarray:
        note, n, worst = self.note, self.note.n_assets, self.worst
        self.brownian += move
        level = (self.start[0] + self.drift[0] * now)[:, None]
        x = note.vols[:, None] * self.brownian + level
        self.lowest_other(x)
        np.minimum(self.others[0], x[0], out=worst[0])
        size = Bump("vega").size
        for i in range(n):
            for row in (1 + 2 * i, 2 + 2 * i):
                moved = x[i] + (self.start[row, i] - self.start[0, i])
                np.minimum(self.others[i], moved, out=worst[row])
            wider = size * self.brownian[i]
            for row, side in ((1 + 2 * (n + i), -1), (2 + 2 * (n + i), 1)):
                change = (self.drift[row, i] - self.drift[0, i]) * now
                moved = x[i] + side * wider + change
                np.minimum(self.others[i], moved, out=worst[row])
        for row, (turn, own) in enumerate(zip(self.turns, self.turned), 1 + 4 * n):
            own += turn @ move
            np.min(note.vols[:, None] * own + level, axis=0, out=worst[row])
        for row in (-2, -1):
            np.add(worst[0], (self.drift[row, 0] - self.drift[0, 0]) * now, worst[row])
        return worst

    def shift(self, gathered: np.ndarray) -> np.ndarray:
        shift = self.gather @ gathered
        shift[self.delta_rows] = shift[0]
        return shift

    def each(self, function, *inputs: np.ndarray) -> np.ndarray:
        """``function`` of every element, worked out once where a moved price has not
        changed any of the inputs."""
        rows = self.delta_rows
        result = np.empty_like(inputs[0])
        result[rows.stop :] = function(*(value[rows.stop :] for value in inputs))
        result[0] = function(*(value[0] for value in inputs))
        result[rows] = result[0]
        changed = np.zeros(result[rows].shape, dtype=bool)
        for value in inputs:
            changed |= value[rows] != value[0]
        result[rows][changed] = function(*(value[rows][changed] for value in inputs))
        return result

    def lowest_other(self, x: np.ndarray) -> None:
        """For each stock, the lowest of all the others."""
        others, n = self.others, len(x)
        others[0] = np.inf
        for i in range(1, n):
            np.minimum(others[i - 1], x[i - 1], out=others[i])
        after = np.full(x.shape[1], np.inf)
        for i in range(n - 2, -1, -1):
            np.minimum(after, x[i + 1], out=after)
            np.minimum(others[i], after, out=others[i])


class PlainRule:
    """The contract as written: every decision is a yes or a no."""

    needs_shift = False

    def __init__(self, engine: "ReportEngine", n_paths: int) -> None:
        self.note, self.paths = engine.note, engine.paths
        shape = len(self.paths.markets), n_paths
        self.lowest = np.repeat(self.paths.start.min(axis=1)[:, None], n_paths, 1)
        self.alive = np.ones(shape, dtype=bool)
        self.missed = np.full(shape, self.note.contract.unpaid_coupon_count)
        self.paid = np.zeros(shape)

    def day(self, step: int, worst: np.ndarray) -> None:
        np.minimum(self.lowest, worst, out=self.lowest)

    def observe(self, number: int, worst: np.ndarray, shift) -> None:
        note, contract = self.note, self.note.contract
        called = self.alive & (worst >= note.log_autocall[number])
        due = self.alive & (worst >= note.log_coupon)
        value = called + due * contract.coupon_rate * (self.missed + 1)
        self.alive &= ~called
        if contract.memory_coupon:
            self.missed = np.where(due, 0, self.missed + 1)
        if number == len(note.observation_steps) - 1:
            knocked_in = contract.prior_knock_in_breached | (
                self.lowest <= note.log_knock_in
            )
            principal = np.where(knocked_in, np.exp(np.minimum(worst, 0)), 1.0)
            value = value + self.alive * principal
        self.paid += self.paths.discounts[:, number] * value


class SteeredRule:
    """What the two rules with survival weighting share.

    ``ahead`` is the log move that one unit of shift gives by the interval's end.
    A day knocks in if the shift is below that day's threshold, so the highest one
    decides. It is kept as a distance from the path's own shift.
    """

    needs_shift = True

    def __init__(self, engine: "ReportEngine", n_paths: int) -> None:
        self.note, self.paths, self.profiles = (
            engine.note,
            engine.paths,
            engine.profiles,
        )
        self.shape = len(self.paths.markets), n_paths
        self.interval = 0
        self.paid = np.zeros(self.shape)
        self.weight = np.ones(self.shape)
        self.moved = np.zeros(self.shape)  # What steering has added to the path.
        self.reach = np.full(self.shape, -np.inf)
        self.first = 0
        self.room = np.empty(self.shape)

    def track_knock_in(self, step: int, worst: np.ndarray, moved: np.ndarray) -> None:
        by_day = self.profiles[self.interval][1]
        np.subtract(self.note.log_knock_in, worst, out=self.room)
        self.room -= moved
        self.room *= 1 / by_day[step - 1 - self.first]
        np.maximum(self.reach, self.room, out=self.reach)

    def next_interval(self, step: int) -> None:
        self.interval += 1
        self.first = step
        self.reach.fill(-np.inf)

    def threshold(self, level, worst, moved, shift, ahead) -> np.ndarray:
        """The shift at which the path would end the interval at ``level``."""
        return shift + (level - worst - moved) / ahead

    def survive_call(self, number, worst, shift, ahead):
        """Pay for being called, then steer below the barrier.

        Returns the chance of not being called, and the new shift.
        """
        level, each = self.note.log_autocall[number], self.paths.each
        below = each(ndtr, self.threshold(level, worst, self.moved, shift, ahead))
        self.paid += self.paths.discounts[:, number] * self.weight * (1 - below)
        self.weight *= below
        steered = each(lambda chance, own: draw_between(0.0, chance, own), below, shift)
        self.moved += ahead * (steered - shift)
        return below, steered


def ahead_of(chosen: np.ndarray, ahead: np.ndarray) -> np.ndarray:
    """The row's value of ``ahead`` for every chosen element."""
    return np.broadcast_to(ahead, chosen.shape)[chosen]


def draw_between(low, high, shift) -> np.ndarray:
    """The standard normal at the same rank as ``shift`` between two chances."""
    rank = low + ndtr(shift) * (high - low)
    return ndtri(np.clip(rank, 1e-300, 1 - 1e-16))


class SurviveRule(SteeredRule):
    """Survival weighting at the autocall only. Other decisions stay yes or no."""

    def __init__(self, engine, n_paths) -> None:
        super().__init__(engine, n_paths)
        contract = self.note.contract
        self.missed = np.full(self.shape, contract.unpaid_coupon_count)
        start = self.paths.start.min(axis=1)[:, None] <= self.note.log_knock_in
        self.knocked_in = np.broadcast_to(
            contract.prior_knock_in_breached | start, self.shape
        ).copy()

    def day(self, step: int, worst: np.ndarray) -> None:
        self.track_knock_in(step, worst, self.moved)

    def observe(self, number, worst, shift) -> None:
        note, contract = self.note, self.note.contract
        discount = self.paths.discounts[:, number]
        ahead = self.paths.width * self.profiles[number][1][-1]
        before = self.weight.copy()
        reach = shift + self.reach / self.paths.width
        _, steered = self.survive_call(number, worst, shift, ahead)
        self.knocked_in |= steered <= reach
        level = worst + self.moved
        due = level >= note.log_coupon
        coupon = contract.coupon_rate * (self.missed + 1)
        self.paid += discount * coupon * (before - self.weight + self.weight * due)
        if contract.memory_coupon:
            self.missed = np.where(due, 0, self.missed + 1)
        if number == len(note.observation_steps) - 1:
            principal = np.where(self.knocked_in, np.exp(np.minimum(level, 0)), 1.0)
            self.paid += discount * self.weight * principal
        self.next_interval(note.observation_steps[number])


class SmoothRule(SteeredRule):
    """Every decision replaced by its chance, given the rest of the path.

    The principal is that of a note already knocked in, plus a put that dies when the
    knock-in is touched. The put has a weight and a path of its own, ``put_*``.
    Coupons are paid by ``Coupons``, on the unsteered path.
    """

    def __init__(self, engine, n_paths) -> None:
        super().__init__(engine, n_paths)
        started = self.paths.start.min(axis=1)[:, None] > self.note.log_knock_in
        alive = started & (not self.note.contract.prior_knock_in_breached)
        self.put_weight = np.broadcast_to(alive, self.shape).astype(float)
        self.put_moved = np.zeros(self.shape)

    def day(self, step: int, worst: np.ndarray) -> None:
        self.track_knock_in(step, worst, self.put_moved)

    def observe(self, number, worst, shift) -> None:
        note = self.note
        ahead = self.paths.width * self.profiles[number][1][-1]
        reach = shift + self.reach / self.paths.width
        if number == len(note.observation_steps) - 1:
            self.redeem(number, worst, shift, ahead, reach)
            return
        # Until a path comes near the knock-in, the put's path is the note's.
        near = (self.put_moved != self.moved) | (reach > NO_CHANCE)
        put_moved, own, step = self.put_moved[near], shift[near], ahead_of(near, ahead)
        below, steered = self.survive_call(number, worst, shift, ahead)
        self.put_moved = self.moved.copy()
        level = note.log_autocall[number]
        call = self.threshold(level, worst[near], put_moved, own, step)
        low, high = ndtr(reach[near]), ndtr(call)
        high = np.maximum(low, high)
        below[near] = high - low
        self.put_weight *= below
        put_moved += step * (draw_between(low, high, own) - own)
        self.put_moved[near] = put_moved
        self.next_interval(note.observation_steps[number])

    def redeem(self, number, worst, shift, ahead, reach) -> None:
        """Maturity. The last shift is averaged over by formula."""
        level = self.note.log_autocall[number]
        discount = self.paths.discounts[:, number]

        def growth(moved, limit):
            """The mean of the final performance where the shift is below ``limit``."""
            centre = worst + moved - ahead * shift + ahead**2 / 2
            return np.exp(centre) * ndtr(limit - ahead)

        call = self.threshold(level, worst, self.moved, shift, ahead)
        par = np.minimum(self.threshold(0.0, worst, self.moved, shift, ahead), call)
        principal = growth(self.moved, par) + 1 - ndtr(par)
        self.paid += discount * self.weight * principal

        call = self.threshold(level, worst, self.put_moved, shift, ahead)
        par = self.threshold(0.0, worst, self.put_moved, shift, ahead)
        high = np.maximum(np.minimum(par, call), reach)
        put = ndtr(high) - ndtr(reach)
        put -= growth(self.put_moved, high) - growth(self.put_moved, reach)
        self.paid += discount * self.put_weight * put


class Coupons:
    """Expected coupons, given everything but one shift around each observation date.

    The shifts are zero halfway to the next date, so they do not affect each other and
    chances multiply. ``owed`` is the expected number of missed coupons where alive.
    """

    def __init__(self, engine: "ReportEngine", n_paths: int) -> None:
        self.note, self.paths, self.windows = engine.note, engine.paths, engine.windows
        shape = len(self.paths.markets), n_paths
        self.paid = np.zeros(shape)
        self.alive = np.ones(shape)
        self.owed = np.full(shape, float(self.note.contract.unpaid_coupon_count))

    def settle(self, number: int, worst: np.ndarray, shift: np.ndarray) -> None:
        contract = self.note.contract
        ahead = self.paths.width * self.windows[number][3]
        barriers = self.note.log_coupon, self.note.log_autocall[number]
        due, called = (
            self.paths.each(ndtr, (worst - level) / ahead - shift) for level in barriers
        )
        rate = self.paths.discounts[:, number] * contract.coupon_rate
        owed = self.owed + self.alive if contract.memory_coupon else self.alive
        self.paid += rate * due * owed
        if contract.memory_coupon:
            self.owed = owed * (1 - due)
        self.alive = self.alive * (1 - called)


RULES = {"plain": PlainRule, "survive": SurviveRule, "smooth": SmoothRule}


class ReportEngine:
    def __init__(self, note: WorstOfNote, rule: str, profile: float = PROFILE) -> None:
        self.note, self.rule = note, RULES[rule]
        self.paths = Paths(note)
        self.bumps = self.paths.bumps
        stops = (0, *note.observation_steps)
        self.profiles = [
            shift_profile(note.dt[start:end], profile)
            for start, end in zip(stops[:-1], stops[1:])
        ]
        # (first step, observation, last step, size at the observation, daily shares)
        middles = [(a + b) // 2 for a, b in zip(stops[1:-1], stops[2:])]
        self.windows = []
        for start, date, end in zip((0, *middles), stops[1:], (*middles, stops[-1])):
            dt = note.dt[start:end]
            if date == end:
                share, by_day = shift_profile(dt, 0.0)
                size = float(by_day[-1])
            else:
                share, size = bridge_profile(dt, date - start)
            self.windows.append((start, date, end, size, share))

    def payoffs(self, normals: Iterable[np.ndarray]) -> np.ndarray:
        """Discounted payoffs in every market, shaped (market, path)."""
        note, root_dt = self.note, np.sqrt(self.note.dt)
        moves = (
            root * (note.cholesky @ z) if note.n_assets > 1 else root * z
            for root, z in zip(root_dt, normals)
        )
        return self.payoffs_of_moves(moves)

    def payoffs_of_moves(self, moves: Iterable[np.ndarray]) -> np.ndarray:
        note, paths = self.note, self.paths
        number, window = 0, 0
        smooth = self.rule is SmoothRule
        for step, move in enumerate(moves, 1):
            if step == 1:
                n_paths = move.shape[1]
                paths.begin(n_paths)
                rule = self.rule(self, n_paths)
                coupons = Coupons(self, n_paths) if smooth else None
                gathered = np.zeros_like(move)
                around = np.zeros_like(move)
            root = np.sqrt(note.dt[step - 1])
            worst = paths.advance(move, note.times[step])
            if rule.needs_shift:
                first = note.observation_steps[number - 1] if number else 0
                share = self.profiles[number][0][step - 1 - first]
                gathered += share / root * move
            if smooth:
                start, date, end, _, shares = self.windows[window]
                around += shares[step - 1 - start] / root * move
            rule.day(step, worst)
            if smooth and step == date:
                at_date = worst.copy()
            if smooth and step == end:
                coupons.settle(window, at_date, paths.shift(around))
                around.fill(0)
                window += 1
            if step == note.observation_steps[number]:
                shift = paths.shift(gathered) if rule.needs_shift else None
                rule.observe(number, worst, shift)
                gathered.fill(0)
                number += 1
                if number == len(note.observation_steps):
                    break
        return rule.paid + coupons.paid if smooth else rule.paid

    def controls(self) -> np.ndarray:
        """Final prices less their means, and their slopes in volatility and correlation."""
        paths, note, end = self.paths, self.note, self.note.times[-1]

        def excess(vols, brownian):
            vols = np.asarray(vols)[:, None]
            return np.expm1(vols * brownian - vols**2 * end / 2)

        size = Bump("vega").size
        up, down = (excess(note.vols + side * size, paths.brownian) for side in (1, -1))
        rows = [excess(note.vols, paths.brownian), (up - down) / (2 * size)]
        if paths.turned:
            down, up = (excess(note.vols, turned) for turned in paths.turned)
            # The first stock's own path does not depend on the correlation.
            rows.append(((up - down) / (2 * Bump("correlation").size))[1:])
        return np.concatenate(rows)

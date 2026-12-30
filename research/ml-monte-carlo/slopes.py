"""Every slope of the smoothed note from one simulation, by the chain rule run backwards.
See stages/g1-best-without-ml.md, Amendment 1.
"""

from typing import Iterable

import numpy as np
from scipy.special import ndtr, ndtri

from report import NO_CHANCE, PROFILE, ReportEngine, bumps_of
from worst_of import WorstOfNote

STEP = 1e-5  # For slopes of numbers that do not depend on the path.
SIDES = (-STEP, STEP)
EVERY = slice(None)
FAR = 6.0  # Shifts beyond this are too rare to matter to a knock-in.


def density(x: np.ndarray) -> np.ndarray:
    return np.exp(-x * x / 2) / np.sqrt(2 * np.pi)


def directions_of(note: WorstOfNote, vols, correlation, root):
    """The width of a shift, and the weights that gather it from the base's moves."""
    own = np.linalg.cholesky(correlation) * vols[:, None]
    direction = np.linalg.solve(own, np.ones(len(vols)))
    size = np.linalg.norm(direction)
    return np.array([1 / size]), np.linalg.solve(root.T, direction / size)


class SlopeEngine:
    """The price of ``SmoothRule`` and its slope in every input, from the base market.

    One pass runs forward and keeps a few numbers per observation date. A second runs
    from maturity to today and applies the chain rule. A name with ``_bar`` is the slope
    of the path's value in that number.
    """

    def __init__(self, note: WorstOfNote, profile: float = PROFILE) -> None:
        self.note, n = note, note.n_assets
        self.traders = []  # ``slope_hedge.Trader``s that follow each path.
        self.bumps = bumps_of(n)
        frame = ReportEngine(note, "smooth", profile)
        self.profiles, self.windows = frame.profiles, frame.windows
        root = note.cholesky
        (self.width,), self.gather = directions_of(
            note, note.vols, note.correlation, root
        )
        eye, others = np.eye(n), 1 - np.eye(n)
        moved = [
            (note.vols + s * eye[i], note.correlation) for i in range(n) for s in SIDES
        ]
        if n > 1:
            moved += [(note.vols, note.correlation + s * others) for s in SIDES]
        found = [directions_of(note, *inputs, root) for inputs in moved]
        # Slopes in each volatility, then in the correlation.
        self.width_slopes = np.array(
            [(up[0] - down[0])[0] for down, up in zip(found[::2], found[1::2])]
        ) / (2 * STEP)
        self.gather_slopes = np.array(
            [up[1] - down[1] for down, up in zip(found[::2], found[1::2])]
        ) / (2 * STEP)
        if n > 1:
            down, up = (np.linalg.cholesky(c) for _, c in moved[-2:])
            self.turn = (up - down) / (2 * STEP) @ np.linalg.inv(root)

    def values(self, normals: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Each path's price, and its slopes in the order of ``bumps_of``."""
        note = self.note
        roots = np.sqrt(note.dt)
        moves = (
            root * (note.cholesky @ z) if note.n_assets > 1 else root * z
            for root, z in zip(roots, normals)
        )
        return self.values_of_moves(moves)

    def values_of_moves(self, moves: Iterable[np.ndarray]):
        self.forward(moves)
        self.backward()
        return self.price, self.chain()

    # Forward: the path, its thresholds, and its value.

    def forward(self, moves: Iterable[np.ndarray]) -> None:
        note = self.note
        roots, vols = np.sqrt(note.dt), note.vols[:, None]
        level = np.log(note.performance)[:, None]
        drift = note.log_drift[:, None]
        number, window = 0, 0
        self.dates, self.around = [], []
        for step, move in enumerate(moves, 1):
            if step == 1:
                self.begin(move.shape[1])
                brownian = np.zeros_like(move)
                gathered, around = np.zeros_like(move), np.zeros_like(move)
                reach = Reach(note, move.shape)
                x = np.repeat(level, move.shape[1], axis=1)
                worst = x.min(axis=0)
            self.follow(step - 1, number, x, worst, brownian, gathered, reach)
            first = note.observation_steps[number - 1] if number else 0
            start, date, end, _, shares = self.windows[window]
            day, by_day = step - 1 - first, self.profiles[number][1]
            brownian += move
            gathered += self.profiles[number][0][day] / roots[step - 1] * move
            around += shares[step - 1 - start] / roots[step - 1] * move
            x = vols * brownian + (level + drift * note.times[step])
            worst = x.min(axis=0)
            floor = -(FAR - NO_CHANCE) * self.width
            reach.track(step, x, worst, brownian, self.put_moved, by_day[day], floor)
            if step == date:
                spot = Spot(self, step, x.argmin(axis=0), brownian)
                at_date = worst, spot
            if step == end:
                self.expect_coupons(window, *at_date, around)
                around = np.zeros_like(move)
                window += 1
            if step == note.observation_steps[number]:
                self.settle(number, worst, spot, gathered, reach)
                gathered = np.zeros_like(move)
                reach = Reach(note, move.shape)
                number += 1
                if number == len(note.observation_steps):
                    break
        self.follow(step, number, x, worst, brownian, gathered, reach)
        self.brownian = brownian

    def follow(self, *seen) -> None:
        for trader in self.traders:
            trader.visit(self, *seen)

    def begin(self, n_paths: int) -> None:
        note, contract = self.note, self.note.contract
        worst = np.log(note.performance.min())
        alive = worst > note.log_knock_in and not contract.prior_knock_in_breached
        self.weight, self.moved = np.ones(n_paths), np.zeros(n_paths)
        self.put_weight, self.put_moved = np.full(n_paths, float(alive)), self.moved
        self.price, self.rate_bar = np.zeros(n_paths), np.zeros(n_paths)
        self.alive = np.ones(n_paths)
        self.owed = np.full(n_paths, float(contract.unpaid_coupon_count))

    def pay(self, number: int, amount: np.ndarray) -> None:
        note = self.note
        paid = note.discounts[number] * amount
        self.price += paid
        self.rate_bar -= note.times[note.observation_steps[number]] * paid

    def settle(self, number, worst, spot, gathered, reach) -> None:
        note, size = self.note, self.profiles[number][1][-1]
        shift = self.gather @ gathered
        ahead = self.width * size
        gap = note.log_autocall[number] - worst
        call = shift + (gap - self.moved) / ahead
        put_call = shift + (gap - self.put_moved) / ahead
        low = shift + reach.room / self.width
        date = {
            "number": number,
            "spot": spot,
            "reach": reach,
            "gathered": gathered,
            "shift": shift,
            "worst": worst,
            "call": call,
            "put_call": put_call,
            "low": low,
            "weight": self.weight,
            "moved": self.moved,
            "put_weight": self.put_weight,
            "put_moved": self.put_moved,
        }
        self.dates.append(date)
        if number == len(note.observation_steps) - 1:
            self.redeem(date, ahead)
            return
        below, rank = ndtr(call), ndtr(shift)
        self.pay(number, self.weight * (1 - below))
        steered = ndtri(np.clip(below * rank, 1e-300, 1 - 1e-16))
        self.weight = self.weight * below
        self.moved = self.moved + ahead * (steered - shift)

        near = np.flatnonzero((self.put_moved != date["moved"]) | (low > NO_CHANCE))
        chance, put_steered, floor = below.copy(), steered.copy(), np.zeros_like(low)
        floor[near] = ndtr(low[near])
        chance[near] = np.maximum(ndtr(put_call[near]) - floor[near], 0)
        put_steered[near] = ndtri(
            np.clip(floor[near] + rank[near] * chance[near], 1e-300, 1 - 1e-16)
        )
        self.put_weight = self.put_weight * chance
        self.put_moved = self.put_moved + ahead * (put_steered - shift)
        date |= {
            "below": below,
            "rank": rank,
            "steered": steered,
            "chance": chance,
            "put_steered": put_steered,
        }

    def redeem(self, date: dict, ahead: float) -> None:
        shift = date["shift"]

        def growth(moved, limit):
            centre = date["worst"] + moved - ahead * shift + ahead**2 / 2
            return np.exp(centre) * ndtr(limit - ahead)

        par = np.minimum(shift - (date["worst"] + self.moved) / ahead, date["call"])
        main = growth(self.moved, par)
        put_par = shift - (date["worst"] + self.put_moved) / ahead
        high = np.maximum(np.minimum(put_par, date["put_call"]), date["low"])
        fallen = growth(self.put_moved, high) - growth(self.put_moved, date["low"])
        main_value = main + 1 - ndtr(par)
        put_value = ndtr(high) - ndtr(date["low"]) - fallen
        self.pay(date["number"], self.weight * main_value + self.put_weight * put_value)
        date |= {
            "par": par,
            "put_par": put_par,
            "high": high,
            "main": main,
            "fallen": fallen,
            "main_value": main_value,
            "put_value": put_value,
        }

    def expect_coupons(self, number, worst, spot, around) -> None:
        note, contract = self.note, self.note.contract
        ahead = self.width * self.windows[number][3]
        shift = self.gather @ around
        due_at = (worst - note.log_coupon) / ahead - shift
        called_at = (worst - note.log_autocall[number]) / ahead - shift
        due, called = ndtr(due_at), ndtr(called_at)
        owed = self.owed + self.alive if contract.memory_coupon else self.alive
        self.pay(number, contract.coupon_rate * due * owed)
        self.around.append(
            (number, worst, spot, around, shift, due_at, called_at, due, called, owed)
            + (self.alive,)
        )
        if contract.memory_coupon:
            self.owed = owed * (1 - due)
        self.alive = self.alive * (1 - called)

    # Backward: slopes of the value in each date's numbers.

    def backward(self) -> None:
        n, n_paths = self.note.n_assets, len(self.price)
        self.asset_bar = np.zeros((n, n_paths))  # A stock's log price, all its dates.
        self.vol_bar = np.zeros((n, n_paths))
        self.turn_bar = np.zeros(n_paths)
        self.width_bar = np.zeros(n_paths)
        self.shift_bar = np.zeros((n, n_paths))  # Gathered normals times their slopes.
        self.coupons_backward()
        self.redemption_backward()

    def touch(self, spot: "Spot", bar: np.ndarray, paths=EVERY) -> None:
        """The value moves by ``bar`` for each unit of one stock's log price there."""
        assets = spot.asset, np.arange(len(self.price))[paths]
        self.asset_bar[assets] += bar
        self.vol_bar[assets] += bar * spot.by_vol
        self.turn_bar[paths] += bar * spot.by_correlation
        self.rate_bar[paths] += bar * spot.time

    def coupons_backward(self) -> None:
        note, contract = self.note, self.note.contract
        alive_bar = owed_bar = np.zeros_like(self.price)
        for record in reversed(self.around):
            number, worst, spot, around, shift, due_at, called_at = record[:7]
            due, called, owed, alive = record[7:]
            rate = note.discounts[number] * contract.coupon_rate
            size = self.windows[number][3]
            ahead = self.width * size
            due_bar = owed * (rate - owed_bar) * density(due_at)
            called_bar = -alive * alive_bar * density(called_at)
            both = due_bar + called_bar
            self.touch(spot, both / ahead)
            self.shift_bar -= both * around
            gaps = due_bar * (due_at + shift) + called_bar * (called_at + shift)
            self.width_bar -= gaps / self.width
            before = rate * due + owed_bar * (1 - due)
            alive_bar = alive_bar * (1 - called) + before
            owed_bar = before if contract.memory_coupon else owed_bar

    def redemption_backward(self) -> None:
        last = self.dates[-1]
        bars = self.redeem_backward(last)
        for date in reversed(self.dates[:-1]):
            bars = self.steer_backward(date, *bars)

    def spread(self, date, call_bar, put_call_bar, low_bar, shift_bar, ahead_bar):
        """Pass on slopes in the thresholds. Returns those in the two paths' shifts."""
        size = self.profiles[date["number"]][1][-1]
        ahead, reach = self.width * size, date["reach"]
        self.touch(date["spot"], -(call_bar + put_call_bar) / ahead)
        near = np.flatnonzero(low_bar)
        room_bar = np.zeros_like(low_bar)
        if near.size:
            room_bar[near] = -low_bar[near] / (reach.by_day[near] * self.width)
            self.touch(reach.spot(self, near), room_bar[near], near)
            self.width_bar[near] -= low_bar[near] * reach.room[near] / self.width**2
        shift, total = date["shift"], call_bar + put_call_bar + low_bar + shift_bar
        self.shift_bar += total * date["gathered"]
        gaps = call_bar * (date["call"] - shift) + put_call_bar * (
            date["put_call"] - shift
        )
        self.width_bar += size * ahead_bar - gaps / self.width
        return -call_bar / ahead, -put_call_bar / ahead + room_bar

    def redeem_backward(self, date: dict):
        discount = self.note.discounts[-1]
        ahead = self.width * self.profiles[-1][1][-1]
        shift, low, high, par = (date[k] for k in ("shift", "low", "high", "par"))
        weight, put_weight = discount * date["weight"], discount * date["put_weight"]

        def performance(moved, limit):
            return np.exp(date["worst"] + moved + ahead * (limit - shift))

        at_par = performance(date["moved"], par) * density(par)
        call_bar = weight * (at_par - density(par)) * (par == date["call"])
        level_bar = weight * date["main"]
        shift_bar = -ahead * level_bar
        ahead_bar = (ahead - shift) * level_bar - weight * at_par

        open_, fallen = high > low, put_weight * date["fallen"]
        put_moved = date["put_moved"]
        at_high = performance(put_moved, high) * density(high)
        near = np.flatnonzero(open_ & (low > NO_CHANCE))
        at_low, low_bar = np.zeros_like(low), np.zeros_like(low)
        floor = density(low[near])
        at_low[near] = floor * np.exp(
            date["worst"][near] + put_moved[near] + ahead * (low[near] - shift[near])
        )
        low_bar[near] = -put_weight[near] * (floor - at_low[near])
        ends = open_ & (high == date["put_call"])
        put_call_bar = put_weight * (density(high) - at_high) * ends
        shift_bar = shift_bar + ahead * fallen
        ahead_bar -= (ahead - shift) * fallen
        ahead_bar += put_weight * (at_high * open_ - at_low)
        self.touch(date["spot"], level_bar - fallen)
        moved_bar, put_bar = self.spread(
            date, call_bar, put_call_bar, low_bar, shift_bar, ahead_bar
        )
        return (
            discount * date["main_value"],
            moved_bar + level_bar,
            discount * date["put_value"],
            put_bar - fallen,
        )

    def steer_backward(self, date, weight_bar, moved_bar, put_weight_bar, put_bar):
        number = date["number"]
        discount = self.note.discounts[number]
        ahead = self.width * self.profiles[number][1][-1]
        shift, rank, below = date["shift"], date["rank"], date["below"]
        at_shift = density(shift)

        pull = ahead * moved_bar / density(date["steered"])
        below_bar = date["weight"] * (weight_bar - discount) + pull * rank
        call_bar = below_bar * density(date["call"])
        shift_bar = pull * below * at_shift - ahead * moved_bar
        ahead_bar = moved_bar * (date["steered"] - shift)

        chance = date["chance"]
        put_pull = ahead * put_bar / density(date["put_steered"])
        weighted = date["put_weight"] * put_weight_bar
        open_ = chance > 0
        put_call_bar = (weighted + put_pull * rank) * density(date["put_call"]) * open_
        low_bar = np.zeros_like(shift)
        near = np.flatnonzero(open_ & (date["low"] > NO_CHANCE))
        low_bar[near] = density(date["low"][near]) * (
            put_pull[near] * (1 - rank[near]) - weighted[near]
        )
        shift_bar += put_pull * chance * at_shift - ahead * put_bar
        ahead_bar += put_bar * (date["put_steered"] - shift)
        moved, put_moved = self.spread(
            date, call_bar, put_call_bar, low_bar, shift_bar, ahead_bar
        )
        return (
            discount * (1 - below) + below * weight_bar,
            moved_bar + moved,
            chance * put_weight_bar,
            put_bar + put_moved,
        )

    def chain(self) -> np.ndarray:
        n = self.note.n_assets
        indirect = self.gather_slopes @ self.shift_bar
        indirect += self.width_slopes[:, None] * self.width_bar
        rows = [self.asset_bar, self.vol_bar + indirect[:n]]
        if n > 1:
            rows.append((self.turn_bar + indirect[n])[None])
        return np.concatenate([*rows, self.rate_bar[None]])

    def controls(self) -> np.ndarray:
        """Final prices less their means, and their slopes, as in ``ReportEngine``."""
        note, end = self.note, self.note.times[-1]
        vols = note.vols[:, None]
        final = np.exp(vols * self.brownian - vols**2 * end / 2)
        rows = [final - 1, final * (self.brownian - vols * end)]
        if note.n_assets > 1:
            rows.append((final * vols * (self.turn @ self.brownian))[1:])
        return np.concatenate(rows)


class Spot:
    """One stock on one date for each path: how its log price depends on the inputs."""

    def __init__(self, engine: SlopeEngine, step, asset, brownian) -> None:
        note = engine.note
        self.asset, self.time = asset, note.times[step]
        columns = np.arange(brownian.shape[1])
        vols = note.vols[asset]
        self.by_vol = brownian[asset, columns] - vols * self.time
        self.by_correlation = 0.0
        if note.n_assets > 1:
            turned = np.einsum("pi,ip->p", engine.turn[asset], brownian)
            self.by_correlation = vols * turned


class Reach:
    """The day of an interval that knocks a path in most easily, and its worst stock."""

    def __init__(self, note: WorstOfNote, shape: tuple[int, int]) -> None:
        self.note = note
        self.room = np.full(shape[1], -np.inf)
        self.step = np.zeros(shape[1], dtype=int)
        self.by_day = np.ones(shape[1])
        self.asset = np.zeros(shape[1], dtype=int)
        self.brownian = np.zeros(shape)

    def track(self, step, x, worst, brownian, moved, by_day, floor) -> None:
        room = (self.note.log_knock_in - worst - moved) / by_day
        higher = np.flatnonzero(room > np.maximum(self.room, floor))
        if higher.size:
            self.room[higher] = room[higher]
            self.step[higher], self.by_day[higher] = step, by_day
            self.asset[higher] = x[:, higher].argmin(axis=0)
            self.brownian[:, higher] = brownian[:, higher]

    def spot(self, engine: SlopeEngine, paths: np.ndarray) -> Spot:
        return Spot(
            engine, self.step[paths], self.asset[paths], self.brownian[:, paths]
        )

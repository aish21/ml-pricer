"""Fit a network hedge to one note. Needs PyTorch; see README.md, Resources."""

import math
import time

import numpy as np
import torch

import classical
from network_hedge import NetworkHedge, date_basis, in_logs, n_ramps
from worst_of import RandomSource, WorstOfNote, simulate

CHUNK_PATHS = 16_384  # A quarter of this above 96 dates, to limit memory.
BATCH_PAIRS = 2_048
PEAK_RATE, FINAL_RATE = 4e-3, 1e-4


class DatedLayers(torch.nn.Module):
    """Linear layers whose weights are combinations of the date basis."""

    def __init__(
        self, sizes: list[int], basis: np.ndarray, seed: int, n_assets: int
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.float32))
        self.parts = torch.nn.ParameterList()
        for number, (inputs, outputs) in enumerate(zip(sizes[:-1], sizes[1:])):
            part = torch.zeros(basis.shape[1], outputs, inputs + 1)
            if number < len(sizes) - 2:
                part[0, :, :-1].normal_(0, math.sqrt(2 / inputs))
                part[0, :, -1].uniform_(-1, 1)
            self.parts.append(torch.nn.Parameter(part))
        self.scale = None
        if n_ramps(n_assets):
            scale = torch.zeros(basis.shape[1], n_ramps(n_assets), n_assets)
            scale[0] = 1.0
            self.scale = torch.nn.Parameter(scale)

    def by_date(self) -> list[torch.Tensor]:
        return [self.at_dates(part) for part in self.parts]

    def at_dates(self, part: torch.Tensor) -> torch.Tensor:
        return torch.einsum("jk,koi->joi", self.basis, part)

    def gain(
        self, state: torch.Tensor, move: torch.Tensor, squares=None
    ) -> torch.Tensor:
        """Each path's total gain, for states and asset returns (date, row, path).

        ``squares`` holds the log moves' deviations (date, asset) and correlation.
        """
        coefficients = self(state)
        if self.scale is None:
            return (coefficients * move).sum(dim=(0, 1))
        scale = self.at_dates(self.scale)
        return basket_gains(coefficients, scale, state, move, squares).sum(dim=0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return run_layers(self.by_date(), state)


def run_layers(layers: list[torch.Tensor], state: torch.Tensor) -> torch.Tensor:
    for number, matrix in enumerate(layers):  # state: date, input, path
        if number:
            state = torch.relu(state)
        state = torch.baddbmm(matrix[:, :, -1:], matrix[:, :, :-1], state)
    return state


def basket_gains(coefficients, scale, state, move, squares=None) -> torch.Tensor:
    """Each path's gain on each date. ``squares`` is as in ``DatedLayers.gain``;
    its correlation may also differ by date, shaped (date, 1, 1)."""
    dates, reaches, assets = scale.shape
    ramps = state[:, : reaches * assets].reshape(dates, reaches, assets, -1)
    moves = torch.einsum("jki,jkin,jin->jkn", scale, ramps, move)
    if squares is None:
        return (coefficients * moves).sum(dim=1)
    deviations, correlation = squares
    spread = (scale * deviations[:, None])[..., None] * ramps
    mean = correlation * spread.sum(dim=2) ** 2
    mean = mean + (1 - correlation) * (spread**2).sum(dim=2)
    mean = mean * (move[:, :1] != 0)  # A called path's moves are recorded as 0.
    terms = (moves**2 - mean) / square_unit(deviations)
    return (coefficients * torch.cat([moves, terms], dim=1)).sum(dim=1)


def square_unit(deviations: torch.Tensor) -> torch.Tensor:
    """A typical move on each date. It puts squares on the scale of moves."""
    return deviations.mean(dim=1)[:, None, None]


def stacked(trades: list) -> tuple[torch.Tensor, torch.Tensor]:
    """States and returns by date. Empties the list, so no path is held twice."""
    states, returns = (
        torch.empty(len(trades), *part.shape, dtype=torch.float32) for part in trades[0]
    )
    while trades:
        date = len(trades) - 1
        state, move = trades.pop()
        states[date] = torch.from_numpy(state)
        returns[date] = torch.from_numpy(move)
    return states, returns


def fit_network(
    note: WorstOfNote,
    seed: list[int],
    parts: int,
    hidden: tuple[int, ...],
    steps: int,
    form: str = "return",
) -> tuple[NetworkHedge, dict]:
    """Minimise the variance the engine will see: that of antithetic pair means.

    Paths are simulated afresh for every chunk, so the network never sees one
    twice and cannot memorise them. ``form`` is as in ``classical.fit_hedge``.
    """
    started = time.perf_counter()
    hedge_steps = classical.split_periods(note, parts)
    recorder, squares = NetworkHedge(hedge_steps), None
    if form != "return":
        recorder = in_logs(note, recorder)
    if form == "square":
        deviations = torch.tensor(recorder.deviations, dtype=torch.float32)
        squares = deviations, recorder.correlation
    draw = classical.mirrored(classical.generator(seed))
    ramps = n_ramps(note.n_assets)
    outputs = max(ramps, 1) * (2 if squares else 1)
    sizes = [ramps * note.n_assets + 3, *hidden, outputs]
    basis = date_basis(note, hedge_steps)
    start = int(np.random.SeedSequence(seed).generate_state(1)[0])
    model = DatedLayers(sizes, basis, start, note.n_assets)
    controls = torch.nn.Parameter(torch.zeros(note.n_assets))
    level = torch.nn.Parameter(torch.tensor(1.0))
    optimiser = torch.optim.Adam([*model.parameters(), controls, level], lr=PEAK_RATE)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lambda s: (FINAL_RATE / PEAK_RATE) ** (s / steps) * min(1.0, (s + 1) / 50),
    )

    chunk = CHUNK_PATHS if len(hedge_steps) <= 96 else CHUNK_PATHS // 4
    half, losses, done = chunk // 2, [], 0
    while done < steps:
        source = RandomSource(note, chunk, draw)
        run = simulate(note, source, chunk, recorder)
        states, returns = stacked(run.trades)
        payoffs = torch.from_numpy(run.payoffs.astype(np.float32))
        terminal = torch.from_numpy(run.terminal.astype(np.float32))
        del run
        for first in range(0, half, BATCH_PAIRS):
            if done == steps:
                break
            ends = slice(first, first + BATCH_PAIRS)
            mirror = slice(half + first, half + first + BATCH_PAIRS)
            state = torch.cat([states[..., ends], states[..., mirror]], dim=-1)
            move = torch.cat([returns[..., ends], returns[..., mirror]], dim=-1)
            gain = model.gain(state, move, squares)
            gain = (gain[:BATCH_PAIRS] + gain[BATCH_PAIRS:]) / 2
            pay = (payoffs[ends] + payoffs[mirror]) / 2
            rest = controls @ (terminal[:, ends] + terminal[:, mirror]) / 2
            loss = torch.mean((pay - gain - rest - level) ** 2)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimiser.step()
            schedule.step()
            losses.append(loss.item())
            done += 1
    with torch.no_grad():
        matrices = model.by_date()
        if squares:
            matrices[-1][:, ramps:] /= square_unit(deviations)
        layers = tuple(np.ascontiguousarray(w.numpy()) for w in matrices)
        scale = None if model.scale is None else model.at_dates(model.scale).numpy()
    report = {
        "seconds": time.perf_counter() - started,
        "losses": [float(np.mean(chunk)) for chunk in np.array_split(losses, 10)],
    }
    hedge = NetworkHedge(hedge_steps, layers, scale)
    return hedge if form == "return" else in_logs(note, hedge), report

"""Fit hedges to the noise of deltas and vegas. Needs PyTorch; see README.md, Resources."""

import time

import numpy as np
import torch

from path_feed import Feed, thinned
from report import bumps_of
from run_g1 import BLOCK, widths
from slope_hedge import (
    ALIVE,
    CARRIED,
    CHANGES,
    PER_GREEK,
    PUT_WEIGHT,
    SUMS,
    TERMS,
    WEIGHT,
    SlopeHedge,
    blank_parts,
    roots_of,
    shift_move,
    steps_of,
)
from worst_of import WorstOfNote, log_moves

PEAK_RATE, WARM_UP = 1e-2, 50
Setting = tuple[int, int]  # Hedge dates, and units in each layer.
Tensors = dict[str, torch.Tensor]


def fixed_of(note: WorstOfNote, steps) -> dict[str, np.ndarray]:
    """What the gains need to know of a note, for every date."""
    dates = len(steps)
    along, along_with = shift_move(note)
    return {
        "roots": roots_of(note, steps),
        "rho": np.full(dates, log_moves(note, steps)[1], dtype=np.float32),
        "vols": np.tile(note.vols.astype(np.float32), (dates, 1)),
        "along": np.tile(along, (dates, 1)),
        "along_with": np.tile(along_with, (dates, 1)),
        "periods": np.searchsorted(note.observation_steps, steps, side="right"),
        "owner": np.zeros(len(note.observation_steps), dtype=np.int64),
    }


def outputs(parts: Tensors, offsets, common: torch.Tensor, gap: torch.Tensor):
    dates, n, n_paths = gap.shape
    hidden = torch.bmm(parts["common"], common)[:, :, None] + offsets[..., None]
    hidden = torch.relu(hidden + parts["gap"][..., None, None] * gap[:, None])
    hidden = hidden.reshape(dates, -1, n * n_paths)

    def layer(name, inputs):
        bias = parts[name + "_bias"][..., None]
        return torch.baddbmm(bias, parts[name], inputs)

    hidden = torch.relu(layer("second", hidden))
    average = hidden.reshape(dates, -1, n, n_paths).mean(dim=2)
    return (
        layer("stock", hidden).reshape(dates, -1, n, n_paths),
        layer("path", average).reshape(dates, CHANGES, -1, n_paths),
    )


def sums_of(fixed: Tensors, amounts: torch.Tensor, move: torch.Tensor) -> torch.Tensor:
    """Learned sums of all stocks' moves, the move along the shift, and the learned
    sums' squares less their averages."""
    rho = fixed["rho"][:, None, None]
    learned = (amounts * move[:, None]).sum(dim=2)
    along = (fixed["along"][..., None] * move).sum(dim=1, keepdim=True)
    spread = rho * amounts.sum(dim=2) ** 2 + (1 - rho) * (amounts**2).sum(dim=2)
    return torch.cat([learned, along, learned**2 - spread], dim=1)


def gains(parts: Tensors, offsets, fixed: Tensors, block: Tensors, notes: int = 1):
    """The gain of every delta, then every vega: (note, Greek, path). The dates of all
    notes follow each other, and so do their periods, whose note is ``owner``."""
    move, common = block["move"], block["common"]
    rho = fixed["rho"][:, None, None, None]
    n, n_paths = move.shape[1:]
    by_stock, by_path = outputs(parts, offsets, common, block["gap"])
    amounts, delta, vega = by_stock.split([TERMS, PER_GREEK, PER_GREEK], dim=1)
    sums, held_in_all = sums_of(fixed, amounts, move), amounts.sum(dim=2)

    def linear(greek):
        shared = (greek[:, 2:] * sums[:, :SUMS, None]).sum(dim=1)
        return greek[:, 0] * move + shared

    root, square = fixed["roots"][:, None, None], move**2 - 1
    weight, put_weight = common[:, WEIGHT], common[:, PUT_WEIGHT]
    size = root * (weight + common[:, ALIVE])[:, None]
    first = linear(delta)
    together = rho * held_in_all[:, :, None] + (1 - rho) * amounts
    average = delta[:, 0] + (delta[:, 2:-1] * together).sum(dim=1)
    average = average + delta[:, -1] * fixed["along_with"][..., None]
    of_delta = size * (first + delta[:, 1] * square)
    of_vega = root * (move * first - average) + linear(vega) + vega[:, 1] * square
    of_vega = size * of_vega + block["held"] * of_delta

    ones = torch.ones_like(weight)
    scale = [ones, weight, ones, put_weight, put_weight, weight]
    changes = root * (by_path * sums[:, None]).sum(dim=2)
    changes = changes * torch.stack(scale, dim=1)
    carried, low, turn = changes.split([CARRIED, 1, 1], dim=1)
    of_vega = of_vega + block["turned"] * turn
    if "own" in parts:  # As in ``SlopeHedge.earn_some``.
        low = low * (block["low_vol"] != 0)[:, None]
    low_stock = block["low_stock"].long()[:, None]
    by_date = torch.cat([of_delta, of_vega], dim=1)
    by_date = by_date.scatter_add(1, low_stock, low)
    by_date = by_date.scatter_add(1, n + low_stock, low * block["low_vol"][:, None])
    total = by_date.reshape(notes, -1, 2 * n, n_paths).sum(dim=1)
    by_period = torch.zeros_like(block["tangent"][:, :, 0])
    by_period = by_period.index_add(0, fixed["periods"], carried)
    by_period = (by_period[:, :, None] * block["tangent"]).sum(dim=1)
    return total.index_add(0, fixed["owner"], by_period)


class Model(torch.nn.Module):
    """``SlopeHedge`` for all dates at once. Every date's weights are a shared part and
    its own, so that all dates teach the shared one."""

    def __init__(self, note: WorstOfNote, steps, parts: dict[str, np.ndarray]) -> None:
        super().__init__()
        self.note, self.steps = note, steps
        own = {name: torch.tensor(part) for name, part in parts.items()}
        self.own = torch.nn.ParameterDict(own)
        self.shared = torch.nn.ParameterDict(
            {name: torch.zeros_like(part[:1]) for name, part in own.items()}
        )
        self.names = list(fixed := fixed_of(note, steps))
        for name, value in fixed.items():
            self.register_buffer(name, torch.tensor(value))

    @classmethod
    def of(cls, hedge: SlopeHedge) -> "Model":
        return cls(hedge.note, hedge.steps, hedge.parts)

    @classmethod
    def fresh(cls, note: WorstOfNote, setting: Setting, seed: list[int]) -> "Model":
        dates, units = setting
        rng = np.random.default_rng([*seed, dates, units])
        return cls(note, steps_of(note, dates), blank_parts(dates, units, rng))

    def parts(self) -> Tensors:
        return {name: own + self.shared[name] for name, own in self.own.items()}

    def hedge(self) -> SlopeHedge:
        with torch.no_grad():
            parts = {name: part.cpu().numpy() for name, part in self.parts().items()}
        return SlopeHedge(self.note, self.steps, parts)

    def ready(self) -> tuple[Tensors, torch.Tensor, Tensors]:
        parts = self.parts()
        offsets = (
            parts["vol"][..., None] * self.vols[:, None] + parts["bias"][..., None]
        )
        return parts, offsets, {name: getattr(self, name) for name in self.names}

    def price_gain(self, block: Tensors) -> torch.Tensor:
        """The same network as a hedge of the price: (1, path)."""
        move, common = block["move"], block["common"]
        parts, offsets, fixed = self.ready()
        by_stock, by_path = outputs(parts, offsets, common, block["gap"])
        amounts, own = by_stock[:, :TERMS], by_stock[:, TERMS:]
        gain = (own[:, 0] * move + own[:, 1] * (move**2 - 1)).sum(dim=1)
        gain = gain + (by_path[:, 0] * sums_of(fixed, amounts, move)).sum(dim=1)
        size = self.roots[:, None] * (common[:, WEIGHT] + common[:, ALIVE])
        return (size * gain).sum(dim=0, keepdim=True)

    def gain(self, block: Tensors) -> torch.Tensor:
        """The gain of every delta, then every vega: (Greek, path)."""
        return gains(*self.ready(), block)[0]


def pair_means(values: torch.Tensor) -> torch.Tensor:
    first, second = values.chunk(2, dim=-1)
    return (first + second) / 2


def left_over(samples: torch.Tensor, controls: torch.Tensor) -> torch.Tensor:
    """The variance of pair means once the best mix of controls is taken off."""
    samples, controls = pair_means(samples), pair_means(controls)
    samples = samples - samples.mean(dim=-1, keepdim=True)
    controls = controls - controls.mean(dim=-1, keepdim=True)
    with torch.no_grad():
        mix = torch.linalg.solve(controls @ controls.mT, controls @ samples.mT)
    return ((samples - mix.mT @ controls) ** 2).mean(dim=-1)


def train(
    note: WorstOfNote,
    seed: list[int],
    settings: list[Setting],
    limits,
    blocks: int,
    workers: int,
    aim: str = "slopes",
) -> tuple[dict[Setting, SlopeHedge], dict]:
    """One hedge for each setting, all from the same paths. No path is used twice.
    With ``aim`` "price" it learns from the noise of the price, not of the Greeks."""
    started = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    steps = steps_of(note, max(dates for dates, _ in settings))
    roots = torch.tensor(roots_of(note, steps), device=device)
    kinds = [bump.kind for bump in bumps_of(note.n_assets)][: 2 * note.n_assets]
    units = torch.tensor(widths(kinds) ** -2, dtype=torch.float32, device=device)
    if aim == "price":
        units = units[:1]
    models = {s: Model.fresh(note, s, seed).to(device) for s in settings}
    optimisers = {
        s: torch.optim.Adam(model.parameters(), lr=PEAK_RATE, betas=(0.9, 0.99))
        for s, model in models.items()
    }

    def rate(number: int) -> float:
        return PEAK_RATE * (1 - number / blocks) * min(1.0, (number + 1) / WARM_UP)

    losses = {s: [] for s in settings}
    with Feed(note, steps, limits, seed, blocks, workers, BLOCK) as feed:
        for number, shared in enumerate(feed):
            block = {k: torch.tensor(part, device=device) for k, part in shared.items()}
            with torch.no_grad():
                before = left_over(block[aim], block["controls"]) @ units
            for setting, model in models.items():
                seen = block
                if len(model.steps) < len(steps):
                    seen = thinned(block, roots)
                gain = model.price_gain if aim == "price" else model.gain
                rest = block[aim] - gain(seen)
                loss = left_over(rest, block["controls"]) @ units / before
                optimiser = optimisers[setting]
                for group in optimiser.param_groups:
                    group["lr"] = rate(number)
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                optimiser.step()
                losses[setting].append(loss.detach())
    history = {
        f"{dates}x{size}": [
            float(part.mean()) for part in torch.stack(values).cpu().tensor_split(20)
        ]
        for (dates, size), values in losses.items()
    }
    report = {
        "seconds": time.perf_counter() - started,
        "paths": blocks * BLOCK,
        "device": device,
        "loss": history,
    }
    return {s: model.hedge() for s, model in models.items()}, report

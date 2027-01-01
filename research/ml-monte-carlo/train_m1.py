"""Train the network of ``skew_hedge``. Needs PyTorch; see README.md, Resources.

Other processes make the paths and hand them over in shared memory.
"""

import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from multiprocessing import RawArray
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r1  # noqa: F401
import numpy as np
import torch

import classical
import markets
import skew_hedge
from general_hedge import HEDGE_DATES, Generator, generate, hedge_steps
from markets import KnownSquares
from network_hedge import REACHES, NetworkHedge
from train_general import FINAL_RATE, LEAST_VARIANCE, PEAK_RATE, Pool
from train_network import run_layers
from worst_of import RandomSource

AHEAD = 3  # Pools in memory.
RECORDED = 3  # Moves, moves without the skew, and the skew's factor.

Tensors = dict[str, torch.Tensor]


@dataclass(frozen=True)
class Plan:
    """Every pool holds new notes and new paths, so there is nothing to memorise."""

    seed: tuple[int, ...]
    steps: int
    told: bool
    rate: float = PEAK_RATE
    stocks: tuple[int, ...] = tuple(range(2, 11))
    pool_notes: int = 32  # All with the same number of stocks.
    pool_paths: int = 1_024
    step_notes: int = 16
    step_pairs: int = 128
    saves: int = 50

    @property
    def pool_steps(self) -> int:
        turns = self.pool_paths // 2 // self.step_pairs
        return turns * self.pool_notes // self.step_notes

    @property
    def pools(self) -> int:
        return self.steps // self.pool_steps


def note_and_source(plan: Plan, number: int):
    """Training note ``number``. It does not depend on what the network is told."""
    pool = number // plan.pool_notes
    sizes = np.random.default_rng([*plan.seed, 1, pool])
    rng = np.random.default_rng([*plan.seed, 2, number])
    note = skew_hedge.sample_market(rng, int(sizes.choice(plan.stocks)))
    draw = classical.mirrored(classical.generator([*plan.seed, 3, number]))
    return note, RandomSource(note, plan.pool_paths, draw)


class Recorder(NetworkHedge):
    """Keeps what the network sees and what its gain is worked out from."""

    def design(self, trade: int, state, period: markets.Period):
        return state, np.stack([period.move, period.unskewed, period.factor])


def shapes_of(n_assets: int, n_paths: int) -> list[tuple[int, ...]]:
    return [
        (HEDGE_DATES, len(REACHES) * n_assets + 3, n_paths),
        (HEDGE_DATES, RECORDED, n_assets, n_paths),
    ]


def views(raw, n_assets: int, n_paths: int) -> list[np.ndarray]:
    flat, found, start = np.frombuffer(raw, dtype=np.float32), [], 0
    for shape in shapes_of(n_assets, n_paths):
        end = start + int(np.prod(shape))
        found.append(flat[start:end].reshape(shape))
        start = end
    return found


def begin(plan: Plan, memory) -> None:
    global worker
    worker = plan, memory


def fill(slot: int, number: int) -> dict[str, np.ndarray]:
    """One note's paths into shared memory. Returns what else its gains need."""
    plan, memory = worker
    note, source = note_and_source(plan, number)
    steps = hedge_steps(note)
    run = markets.simulate(note, source, plan.pool_paths, Recorder(steps))
    # A called path's numbers are all recorded as 0, so its expected square is too.
    for kept, parts in zip(
        views(memory[slot], note.n_assets, plan.pool_paths), zip(*run.trades)
    ):
        np.stack(parts, out=kept)
    shared, own = skew_hedge.inputs_for(plan.told, note, steps)
    terms = {
        "payoffs": classical.pair_means(run.payoffs),
        "terminal": classical.pair_means(run.terminal),
        "shared": shared,
        "own": own,
        "roots": KnownSquares.of(note, steps).roots,
        "unit": skew_hedge.square_unit(note, steps),
    }
    return {name: value.astype(np.float32) for name, value in terms.items()}


class Feed:
    """Pools ``first``, ``first + 1``, ... in order, on the device."""

    def __init__(self, plan: Plan, workers: int, device: str, first: int = 0) -> None:
        self.plan, self.device, self.first = plan, device, first
        most = shapes_of(max(plan.stocks), plan.pool_paths)
        size = sum(int(np.prod(shape)) for shape in most)
        self.memory = [RawArray("f", size) for _ in range(AHEAD * plan.pool_notes)]
        self.pool = ProcessPoolExecutor(
            workers, initializer=begin, initargs=(plan, self.memory)
        )

    def __enter__(self) -> "Feed":
        return self

    def __exit__(self, *_) -> None:
        self.pool.shutdown(cancel_futures=True)

    def __iter__(self):
        waiting, notes = deque(), self.plan.pool_notes
        for number in range(self.first, self.plan.pools + AHEAD):
            if len(waiting) == AHEAD or (waiting and number >= self.plan.pools):
                yield self.joined(*waiting.popleft())
            if number < self.plan.pools:
                start = number % AHEAD * notes
                jobs = [
                    self.pool.submit(fill, start + k, number * notes + k)
                    for k in range(notes)
                ]
                waiting.append((start, jobs))

    def joined(self, start: int, jobs) -> Tensors:
        terms = [job.result() for job in jobs]
        pool = {
            name: torch.tensor(np.stack([t[name] for t in terms]), device=self.device)
            for name in terms[0]
        }
        n, paths = pool["terminal"].shape[1], self.plan.pool_paths
        parts = [views(raw, n, paths) for raw in self.memory[start:][: len(jobs)]]
        for name, arrays in zip(("states", "moves"), zip(*parts)):
            whole = torch.empty(len(jobs), *arrays[0].shape, device=self.device)
            for row, array in zip(whole, arrays):
                row.copy_(torch.from_numpy(array))
            pool[name] = whole
        pool["terminal"] -= pool["terminal"].mean(dim=2, keepdim=True)
        pool["variance"] = Pool.left_over(pool["payoffs"], pool["terminal"])
        return pool


def gains_of(weights, version: str, pool: Tensors, notes, pairs: slice):
    """The hedge's gain for each chosen note and pair: ``RicherNetworkHedge.gain``."""

    def both(values):  # Each path and its mirror image, dates of all notes.
        halves = values[notes].split(values.shape[-1] // 2, dim=-1)
        return torch.cat([half[..., pairs] for half in halves], -1).flatten(0, 1)

    state, recorded = both(pool["states"]), both(pool["moves"])
    shared, own, roots, unit = (
        pool[name][notes].flatten(0, 1) for name in ("shared", "own", "roots", "unit")
    )
    layers, scale = generate(weights, version, shared, own, torch.cat)
    value = run_layers(layers, state)
    move, unskewed, factor = recorded.unbind(1)
    dates, reaches, assets = scale.shape
    ramps = state[:, : reaches * assets].reshape(dates, reaches, assets, -1)
    weight = scale[..., None] * ramps
    moves = torch.einsum("dkip,dip->dkp", weight, move)
    weight = weight * factor[:, None]
    baskets = torch.einsum("dkip,dip->dkp", weight, unskewed)
    spread = torch.einsum("dij,dkjp->dkip", roots, weight)
    squares = (baskets**2 - (spread**2).sum(dim=2)) / unit[:, None, None]
    gains = (value * torch.cat([moves, squares], dim=1)).sum(dim=1)
    gains = gains.reshape(len(notes), -1, gains.shape[-1]).sum(dim=1)
    return sum(gains.split(gains.shape[1] // 2, dim=1)) / 2


def loss_of(weights, version: str, pool: Tensors, notes, pairs: slice):
    """R4's: the mean share of the engine's variance that the hedge leaves."""
    controls = pool["terminal"][notes][..., pairs]
    controls = controls - controls.mean(dim=2, keepdim=True)
    gains = gains_of(weights, version, pool, notes, pairs)
    rest = Pool.left_over(pool["payoffs"][notes][:, pairs] - gains, controls)
    return (rest / (pool["variance"][notes] + LEAST_VARIANCE)).mean()


def train(plan: Plan, start: Generator, workers: int, saved: Path | None = None):
    """A stopped run carries on from ``saved``, which is written between pools."""
    started, before = time.perf_counter(), 0.0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = {
        name: torch.tensor(value, device=device, requires_grad=True)
        for name, value in start.weights.items()
    }
    optimiser = torch.optim.Adam(weights.values(), lr=plan.rate)
    losses: list = []
    if saved and saved.exists():
        state = torch.load(saved, map_location=device)
        with torch.no_grad():
            for name, value in weights.items():
                value.copy_(state["weights"][name])
        optimiser.load_state_dict(state["optimiser"])
        losses, before = list(state["losses"]), state["seconds"]
    every = max(1, plan.pools // plan.saves)

    def seconds() -> float:
        return before + time.perf_counter() - started

    first = len(losses) // plan.pool_steps
    with Feed(plan, workers, device, first) as feed:
        for number, pool in enumerate(feed, first):
            rng = np.random.default_rng([*plan.seed, 4, number])
            new = []
            for begun in range(0, plan.pool_paths // 2, plan.step_pairs):
                pairs = slice(begun, begun + plan.step_pairs)
                order = rng.permutation(plan.pool_notes)
                for chosen in np.split(order, plan.pool_notes // plan.step_notes):
                    done = len(losses) + len(new)
                    fall = (FINAL_RATE / PEAK_RATE) ** (done / plan.steps)
                    for group in optimiser.param_groups:
                        group["lr"] = plan.rate * fall * min(1, (done + 1) / 200)
                    loss = loss_of(weights, start.version, pool, chosen, pairs)
                    optimiser.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(weights.values(), 1.0)
                    optimiser.step()
                    new.append(loss.detach())
            losses += torch.stack(new).tolist()
            pool.clear()  # Before the next one is put on the device.
            if saved and (number + 1) % every == 0:
                state = {
                    "weights": {k: v.detach() for k, v in weights.items()},
                    "optimiser": optimiser.state_dict(),
                    "losses": losses,
                    "seconds": seconds(),
                }
                torch.save(state, saved.with_suffix(".part"))
                saved.with_suffix(".part").replace(saved)
                recent = np.mean(losses[-every * plan.pool_steps :])
                done, minutes = len(losses), seconds() / 60
                print(f"{done} {recent:.4f} {minutes:.1f} min", flush=True)
    report = {
        "seconds": seconds(),
        "losses": [float(np.mean(part)) for part in np.array_split(losses, 20)],
    }
    trained = {name: value.detach().cpu().numpy() for name, value in weights.items()}
    return replace(start, weights=trained), report

"""Train one hedge for every note. Needs PyTorch; see README.md, Resources."""

import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import RawArray
from pathlib import Path

import numpy as np
import torch

from choosing import Kept
from general_hedge import features
from general_slopes import HEDGE_DATES, GeneralHedge, blank_weights, parts_of
from path_feed import Paths, views
from report import bumps_of
from run_g1 import Methods, widths
from slope_hedge import steps_of
from train_g2 import Tensors, fixed_of, gains, left_over
from worst_of import NARROW, NoteRange, sample_note

AHEAD = 3  # Notes waiting, for each worker.
STEEPEST = 32  # Paths that are bumped to find the cap on slopes.
# A note that is called at once on nearly every path has almost no noise to remove.
LEAST_NOISE = 1e-3


@dataclass(frozen=True)
class Plan:
    """Every block is a new note with new paths, so there is nothing to memorise."""

    seed: tuple[int, ...]
    steps: int
    stocks: tuple[int, ...] = (5,)
    within: NoteRange = NARROW
    units: int = 8
    notes: int = 4  # In each step, all with the same number of stocks.
    paths: int = 2_048  # Of each note.
    rate: float = 2e-3
    again: int = 8  # Steps until a batch is used a second time. 0 is never.

    def n_assets(self, step: int) -> int:
        rng = np.random.default_rng([*self.seed, 1, step])
        return int(rng.choice(self.stocks))


def note_for(plan: Plan, number: int):
    rng = np.random.default_rng([*plan.seed, 2, number])
    return sample_note(rng, within=plan.within)(plan.n_assets(number // plan.notes))


def begin(plan: Plan, memory) -> None:
    global worker
    worker = plan, memory


def fill(slot: int, number: int) -> tuple[dict, dict[str, np.ndarray]]:
    """One note's paths into shared memory. Returns their shapes, and what else its
    gains need."""
    plan, memory = worker
    note = note_for(plan, number)
    steps = steps_of(note, HEDGE_DATES)
    paths = Paths(note, steps, np.inf)
    seed = [*plan.seed, 3, number]
    shapes = paths.shapes(plan.paths)
    block = views(memory[slot], shapes)
    kept = Kept(note, plan.paths)
    paths.block(seed, plan.paths, block, kept.through)
    cap(note, block["slopes"], kept.normals)
    shared, own = features(note, steps)
    return shapes, {**fixed_of(note, steps), "shared": shared, "own": own}


def cap(note, slopes: np.ndarray, normals: np.ndarray) -> None:
    """The cap of ``run_g1.Methods``, from the steepest paths only, which is cheap."""
    size = np.abs(slopes) / np.abs(slopes).mean(axis=1, keepdims=True).clip(1e-9)
    steep = np.argsort(size.max(axis=0))[-STEEPEST:]
    methods = Methods(note)
    methods.cap(list(normals[:, :, steep].astype(float)))
    limits = methods.limits[1 : 1 + len(slopes)]
    np.clip(slopes, -limits, limits, out=slopes)


def batches(plan: Plan, workers: int, first: int, device: str):
    """The notes of steps ``first``, ``first + 1``, ... in order, on the device."""
    n, ahead = max(plan.stocks), max(2, -(-AHEAD * workers // plan.notes))
    by_path = HEDGE_DATES * (4 * n + 11) + 8 * n * max(plan.within.observations)
    size = (by_path + 5 * n) * plan.paths  # More than ``Paths.shapes`` ever needs.
    memory = [RawArray("f", size) for _ in range(ahead * plan.notes)]
    pool = ProcessPoolExecutor(workers, initializer=begin, initargs=(plan, memory))
    waiting = deque()
    try:
        for step in range(first, plan.steps + ahead):
            if step - first >= ahead and waiting:
                yield joined(waiting.popleft(), memory, device)
            if step < plan.steps:
                start = (step - first) % ahead * plan.notes
                waiting.append(
                    [
                        (start + k, pool.submit(fill, start + k, step * plan.notes + k))
                        for k in range(plan.notes)
                    ]
                )
    finally:
        pool.shutdown(cancel_futures=True)


def joined(notes, memory, device: str) -> tuple[Tensors, Tensors]:
    """Paths and terms of several notes, their dates and periods one after another."""
    blocks, terms, periods = [], [], 0
    for number, (slot, job) in enumerate(notes):
        shapes, term = job.result()
        size = sum(int(np.prod(shape)) for shape in shapes.values())
        flat = torch.tensor(
            np.frombuffer(memory[slot], np.float32, size), device=device
        )
        parts = flat.split([int(np.prod(shape)) for shape in shapes.values()])
        blocks.append({k: v.reshape(shapes[k]) for k, v in zip(shapes, parts)})
        term["periods"] = term["periods"] + periods
        term["owner"] = term["owner"] + number
        periods += len(term["owner"])
        terms.append(term)
    alone = "slopes", "controls"  # One table for each note, not for each date.
    block = {
        name: (torch.stack if name in alone else torch.cat)([b[name] for b in blocks])
        for name in blocks[0]
    }
    fixed = {
        name: torch.tensor(
            np.concatenate([term[name] for term in terms]), device=device
        )
        for name in terms[0]
    }
    return block, fixed


def gains_of(weights: Tensors, block: Tensors, fixed: Tensors, notes: int):
    parts = parts_of(weights, fixed["shared"], fixed["own"])
    offsets = parts["vol"][..., None] * fixed["vols"][:, None]
    offsets = offsets + parts["bias"][..., None] + parts["own"]
    return gains(parts, offsets, fixed, block, notes)


def train(plan: Plan, workers: int, saved: Path | None = None) -> tuple:
    """A stopped run carries on from ``saved`` exactly."""
    started = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = blank_weights(plan.units, [*plan.seed, 0])
    weights = {k: torch.tensor(v, device=device) for k, v in start.items()}
    weights = {name: value.requires_grad_() for name, value in weights.items()}
    optimiser = torch.optim.Adam(weights.values(), betas=(0.9, 0.99))
    losses, before = [], 0.0
    if saved and saved.exists():
        state = torch.load(saved, map_location=device)
        with torch.no_grad():
            for name, value in weights.items():
                value.copy_(state["weights"][name])
        optimiser.load_state_dict(state["optimiser"])
        losses, before = list(state["losses"]), state["seconds"]
    units = {
        n: torch.tensor(
            widths([bump.kind for bump in bumps_of(n)][: 2 * n]) ** -2,
            dtype=torch.float32,
            device=device,
        )
        for n in plan.stocks
    }

    def seconds() -> float:
        return before + time.perf_counter() - started

    def learn(block: Tensors, fixed: Tensors) -> torch.Tensor:
        unit = units[block["move"].shape[1]]
        with torch.no_grad():
            whole = left_over(block["slopes"], block["controls"]) @ unit + LEAST_NOISE
        rest = block["slopes"] - gains_of(weights, block, fixed, plan.notes)
        loss = (left_over(rest, block["controls"]) @ unit / whole).mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights.values(), 1.0)
        optimiser.step()
        return loss.detach()

    # A run that carries on first makes the batches it still has to use again.
    earlier, start = deque(), len(losses)
    first = max(0, start - plan.again)
    for step, batch in enumerate(batches(plan, workers, first, device), first):
        earlier.append(batch)
        old = earlier.popleft() if len(earlier) > plan.again else None
        if step < start:
            continue
        for group in optimiser.param_groups:
            group["lr"] = plan.rate * (1 - step / plan.steps) * min(1, (step + 1) / 200)
        losses.append(learn(*batch))  # On notes that it has never seen.
        if plan.again and old:
            learn(*old)
        if saved and (step + 1) % max(1, plan.steps // 50) == 0:
            latest = [loss for loss in losses if torch.is_tensor(loss)]
            losses[-len(latest) :] = torch.stack(latest).tolist()
            state = {
                "weights": {name: value.detach() for name, value in weights.items()},
                "optimiser": optimiser.state_dict(),
                "losses": losses,
                "seconds": seconds(),
            }
            torch.save(state, saved.with_suffix(".part"))
            saved.with_suffix(".part").replace(saved)
            recent = np.mean(losses[-max(1, plan.steps // 50) :])
            print(f"{step + 1} {recent:.4f} {seconds() / 60:.1f} min", flush=True)
    losses = [float(x) for x in losses]
    report = {
        "seconds": seconds(),
        "notes": plan.steps * plan.notes,
        "loss": [float(np.mean(part)) for part in np.array_split(losses, 20)],
    }
    trained = {name: value.detach().cpu().numpy() for name, value in weights.items()}
    return GeneralHedge(trained), report

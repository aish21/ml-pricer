"""Train the chooser of correction paths. ``examples`` needs no PyTorch."""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import choosing
import greeks
from chooser import Chooser, RunnerUp, features
from report import bumps_of
from run_g0 import BLOCK
from run_g1 import widths
from run_g2 import capped
from worst_of import NARROW, WIDE, sample_note

KEPT = 4_096


def example(seed: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """One random note: what the chooser sees, and each path's squared correction."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 11))
    note = sample_note(rng, within=NARROW if rng.random() < 0.5 else WIDE)(n)
    units = widths([bump.kind for bump in bumps_of(n)])[: 2 * n, None]
    methods = capped(note, list(greeks.normals_of(note, BLOCK, [*seed, 0])))
    methods.slopes.traders = [runner := RunnerUp()]
    normals = list(greeks.normals_of(note, BLOCK, [*seed, 1]))
    rows = slice(1, 1 + 2 * n)
    slopes = methods.slopes.values(normals)[1][: 2 * n]
    held = np.clip(slopes, -methods.limits[rows], methods.limits[rows])
    bumped = methods.greeks_of(methods.engines["smooth"].payoffs(normals))[rows]
    kept = rng.choice(BLOCK, KEPT, replace=False)
    square = (((bumped - held) / units) ** 2).mean(axis=0)
    seen = features(methods.slopes, runner, slopes / units)
    return seen[:, kept], square[kept].astype(np.float32)


def examples(seed: int, notes: int, workers: int) -> tuple[np.ndarray, np.ndarray]:
    with ProcessPoolExecutor(workers) as pool:
        made = list(pool.map(example, [[seed, k] for k in range(notes)], chunksize=4))
    return np.stack([seen for seen, _ in made]), np.stack(
        [square for _, square in made]
    )


def waste(log_size, square):
    """For each note: the noise that picking adds times the paths picked, over that of
    picking evenly, as a logarithm. Uses the floor of ``choosing.chances``."""
    import torch

    size = torch.softmax(log_size, dim=1) * log_size.shape[1]
    chance = (size + choosing.FLOOR) / (1 + choosing.FLOOR)
    return torch.log((square / chance).mean(dim=1) / square.mean(dim=1))


def train(seen, square, units: tuple[int, ...], seed: int, steps: int):
    import torch

    started = time.perf_counter()
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    useful = (
        square.mean(axis=1) > 1e-6
    )  # Some notes are called at once and need nothing.
    seen = torch.tensor(seen[useful], device=device).swapaxes(1, 2)
    square = torch.tensor(square[useful], device=device)
    held_out = max(1, len(seen) // 10)
    sizes, layers = [seen.shape[2], *units, 1], []
    for before, after in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(before, after), torch.nn.ReLU()]
    model = torch.nn.Sequential(*layers[:-1]).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=3e-3)
    schedule = torch.optim.lr_scheduler.LinearLR(optimiser, 1.0, 0.01, steps)
    for _ in range(steps):
        batch = torch.randint(held_out, len(seen), (32,), device=device)
        loss = waste(model(seen[batch])[..., 0], square[batch]).mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
    with torch.no_grad():
        scores = [
            float(waste(model(part)[..., 0], target).mean())
            for part, target in (
                (seen[:held_out], square[:held_out]),
                (seen[held_out : 2 * held_out], square[held_out : 2 * held_out]),
            )
        ]
    linear = [layer for layer in model if isinstance(layer, torch.nn.Linear)]
    chooser = Chooser(
        tuple(
            (part.weight.detach().cpu().numpy(), part.bias.detach().cpu().numpy())
            for part in linear
        )
    )
    return chooser, {
        "notes": len(seen),
        "seconds": time.perf_counter() - started,
        "less_noise_on_new_notes": float(np.exp(-scores[0])),
        "less_noise_on_training_notes": float(np.exp(-scores[1])),
    }

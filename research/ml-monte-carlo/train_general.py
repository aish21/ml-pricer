"""Train one generator on many notes. Needs PyTorch; see README.md, Resources."""

import time
from pathlib import Path

import numpy as np
import torch

import classical
from general_hedge import (
    Generator,
    blank_weights,
    features,
    generate,
    hedge_steps,
)
from network_hedge import NetworkHedge, in_logs
from train_network import basket_gains, run_layers, stacked
from worst_of import NARROW, NoteRange, RandomSource, WorstOfNote, sample_note, simulate

# Each pool is spent in steps of 16 of its notes and 128 pairs of each.
POOL_NOTES, POOL_PATHS = 64, 1_024
STEP_NOTES, STEP_PAIRS = 16, 128
PEAK_RATE, FINAL_RATE = 2e-3, 2e-5
# Added to the engine's variance in the loss. Some notes are called at once on every
# sampled path, so theirs is zero. A typical one is 0.015.
LEAST_VARIANCE = 1e-4


def tensors(weights: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {name: torch.tensor(value) for name, value in weights.items()}


class Pool:
    """Fresh paths of several notes that have the same number of assets."""

    def __init__(self, notes: list[WorstOfNote], rngs, n_paths: int) -> None:
        self.pairs = n_paths // 2
        columns = [self.one_note(*cell, n_paths) for cell in zip(notes, rngs)]
        self.states, self.moves, self.payoffs, terminal, *of_note = (
            torch.stack(column) for column in zip(*columns)
        )
        self.shared, self.own, self.deviations, self.correlation = of_note
        self.terminal = terminal - terminal.mean(dim=2, keepdim=True)
        self.variance = self.left_over(self.payoffs, self.terminal)

    @staticmethod
    def one_note(note, rng, n_paths) -> list[torch.Tensor]:
        steps = hedge_steps(note)
        recorder = in_logs(note, NetworkHedge(steps))
        source = RandomSource(note, n_paths, classical.mirrored(rng))
        run = simulate(note, source, n_paths, recorder)
        arrays = [
            classical.pair_means(run.payoffs),
            classical.pair_means(run.terminal),
            *features(note, steps),
            recorder.deviations,
            np.full((len(steps), 1, 1), recorder.correlation),
        ]
        return [
            *stacked(run.trades),
            *(torch.from_numpy(a.astype(np.float32)) for a in arrays),
        ]

    @staticmethod
    def left_over(values: torch.Tensor, controls: torch.Tensor) -> torch.Tensor:
        """Each note's variance after the best multiples of the final prices."""
        values = values - values.mean(dim=1, keepdim=True)
        axes = torch.linalg.qr(controls.transpose(1, 2)).Q  # note, pair, asset
        fitted = torch.einsum("npi,np->ni", axes, values)
        freedom = values.shape[1] - 1 - axes.shape[2]
        return ((values**2).sum(dim=1) - (fitted**2).sum(dim=1)) / freedom

    def gains(self, weights, version: str, notes, pairs: slice) -> torch.Tensor:
        """The hedge's gain for each chosen note and pair."""

        def both(values):  # Each path and its mirror image, dates of all notes.
            halves = values[notes].split(self.pairs, dim=-1)
            return torch.cat([half[..., pairs] for half in halves], -1).flatten(0, 1)

        state, move = both(self.states), both(self.moves)
        shared, own, deviations, correlation = (
            values[notes].flatten(0, 1)
            for values in (self.shared, self.own, self.deviations, self.correlation)
        )
        layers, scale = generate(weights, version, shared, own, torch.cat)
        gains = basket_gains(
            run_layers(layers, state), scale, state, move, (deviations, correlation)
        )
        gains = gains.reshape(len(notes), -1, gains.shape[-1]).sum(dim=1)
        return sum(gains.split(gains.shape[1] // 2, dim=1)) / 2

    def loss(self, gains: torch.Tensor, notes, pairs: slice) -> torch.Tensor:
        """The mean share of the engine's variance that the hedge leaves."""
        controls = self.terminal[notes][..., pairs]
        controls = controls - controls.mean(dim=2, keepdim=True)
        rest = self.left_over(self.payoffs[notes][:, pairs] - gains, controls)
        return (rest / (self.variance[notes] + LEAST_VARIANCE)).mean()


def train(
    version: str,
    seed: list[int],
    steps: int,
    sizes: tuple[int, ...],
    within: NoteRange = NARROW,
    checkpoint: Path | None = None,
) -> tuple[Generator, dict]:
    """Every pool holds new notes and new paths, so there is nothing to memorise.

    If ``checkpoint`` exists, a stopped run carries on from it exactly.
    """
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    start = blank_weights(version, [*seed, 1])
    weights = {name: value.requires_grad_() for name, value in tensors(start).items()}
    optimiser = torch.optim.Adam(weights.values(), lr=PEAK_RATE)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lambda s: (FINAL_RATE / PEAK_RATE) ** (s / steps) * min(1.0, (s + 1) / 200),
    )
    losses, done, saved = [], 0, 0
    if checkpoint and checkpoint.exists():
        state = torch.load(checkpoint)
        rng.bit_generator.state = state["rng"]
        with torch.no_grad():
            for name, value in weights.items():
                value.copy_(state["weights"][name])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        losses = state["losses"]
        done = saved = len(losses)
        started -= state["seconds"]
    while done < steps:
        if checkpoint and done - saved >= steps // 50:
            state = {
                "rng": rng.bit_generator.state,
                "weights": {k: v.detach() for k, v in weights.items()},
                "optimiser": optimiser.state_dict(),
                "schedule": schedule.state_dict(),
                "losses": losses,
                "seconds": time.perf_counter() - started,
            }
            torch.save(state, checkpoint.with_suffix(".part"))
            checkpoint.with_suffix(".part").replace(checkpoint)
            saved = done
        n_assets = int(rng.choice(sizes))
        notes = [sample_note(rng, within=within)(n_assets) for _ in range(POOL_NOTES)]
        pool = Pool(notes, [rng] * POOL_NOTES, POOL_PATHS)
        for first in range(0, pool.pairs, STEP_PAIRS):
            pairs = slice(first, first + STEP_PAIRS)
            for chosen in np.split(
                rng.permutation(POOL_NOTES), POOL_NOTES // STEP_NOTES
            ):
                if done == steps:
                    break
                loss = pool.loss(
                    pool.gains(weights, version, chosen, pairs), chosen, pairs
                )
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(weights.values(), 1.0)
                optimiser.step()
                schedule.step()
                losses.append(loss.item())
                done += 1
                if done % max(1, steps // 20) == 0:
                    recent = np.mean(losses[-(steps // 20) :])
                    minutes = (time.perf_counter() - started) / 60
                    print(
                        f"{version} {done} {recent:.4f} {minutes:.1f} min", flush=True
                    )
    report = {
        "seconds": time.perf_counter() - started,
        "losses": [float(np.mean(part)) for part in np.array_split(losses, 20)],
    }
    trained = {name: value.detach().numpy() for name, value in weights.items()}
    return Generator(version, trained), report

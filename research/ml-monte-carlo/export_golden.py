"""Freeze what the general network does on a few notes, for the app's tests.

The app has its own copy of the engine and the network. Rule 5 of the sealed audit
says that it must give the same prices from the same random numbers.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import classical
from general_hedge import Generator
from src.final.phoenix_contract import PhoenixSingleV3Contract
from worst_of import RandomSource, WorstOfNote, simulate

PATHS = 8192
SHOWN = 8  # Single samples kept for each note, beside the means.
# observations, autocall, coupon barrier, coupon, knock-in, memory, rate, correlation, stocks
CASES = (
    (2, 1.05, 0.8, 0.04, 0.6, False, 0.02, 0.3, 2),
    (12, 1.0, 0.7, 0.01, 0.5, True, 0.04, 0.55, 3),
    (4, 0.95, 0.65, 0.02, 0.6, True, 0.0, 0.0, 5),
    (6, 1.1, 0.9, 0.03, 0.75, False, 0.05, 0.9, 10),
)


def build(case) -> WorstOfNote:
    n, autocall, coupon_barrier, coupon, knock_in, memory, rate, rho, assets = case
    contract = PhoenixSingleV3Contract(
        reference_level=1.0,
        maturity_years=1.0,
        observation_times_years=tuple(np.arange(1, n + 1) / n),
        autocall_barrier_fracs=(autocall,) * n,
        coupon_barrier_frac=coupon_barrier,
        coupon_rate=coupon,
        knock_in_frac=knock_in,
        prior_knock_in_breached=False,
        memory_coupon=memory,
    )
    return WorstOfNote(
        contract,
        np.ones(assets),
        rate,
        np.linspace(0, 0.04, assets),
        np.linspace(0.15, 0.6, assets),
        np.full((assets, assets), rho) + (1 - rho) * np.eye(assets),
    )


def frozen(case, seed: int, network: Generator) -> dict:
    note = build(case)
    source = RandomSource(note, PATHS, classical.mirrored(classical.generator(seed)))
    run = simulate(note, source, PATHS, network.hedge_for(note))
    names = (
        "observations autocall_barrier coupon_barrier coupon_rate knock_in "
        "memory_coupon rate correlation"
    ).split()
    return {
        "note": {
            **dict(zip(names, case)),
            "vols": note.vols.tolist(),
            "dividends": note.dividends.tolist(),
        },
        "seed": seed,
        "payoff_mean": run.payoffs.mean(),
        "hedged_mean": (run.payoffs - run.gain).mean(),
        "hedged_std": classical.pair_means(run.payoffs - run.gain).std(ddof=1),
        "payoffs": run.payoffs[:SHOWN].tolist(),
        "gains": run.gain[:SHOWN].tolist(),
        "terminal": run.terminal[:, 0].tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    network = Generator.load(Path(__file__).parent / "models" / "general.npz")
    cases = [frozen(case, 100 + i, network) for i, case in enumerate(CASES)]
    text = json.dumps({"paths": PATHS, "cases": cases}, indent=1)
    parser.parse_args().out.write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

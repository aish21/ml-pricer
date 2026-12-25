"""How much bias comes from fitting the final-price controls on the paths they correct.

``classical.remove_controls`` fits its coefficients on each block of paths and then
corrects the same block. This compares that with coefficients from all the other
blocks, which are independent of the block and so add no bias. Written after the
audit, to explain its result (log entry 024). It changes no verdict.

    python research/ml-monte-carlo/check_control_bias.py <prices> --workers 5 --out <file>
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Imported first: it limits the maths library to one thread and sets the path.
import run_r5
import numpy as np

import classical
from general_hedge import Generator
from worst_of import RandomSource, simulate

BLOCKS = 128
STREAM = 5  # The audit uses 1 to 4.


def block_means(samples: np.ndarray, controls: np.ndarray):
    """Each block's mean, with coefficients from that block and from the others.

    ``samples`` is blocks × paths and ``controls`` is blocks × controls × paths.
    """
    means, control_means = samples.mean(axis=-1), controls.mean(axis=-1)
    centred = controls - control_means[..., None]
    grams = centred @ centred.transpose(0, 2, 1)
    targets = centred @ samples[..., None]

    def corrected(gram, target):
        beta = np.linalg.solve(gram, target)[..., 0]
        return means - (beta * control_means).sum(axis=1)

    return (
        corrected(grams, targets),
        corrected(grams.sum(axis=0) - grams, targets.sum(axis=0) - targets),
    )


def mean_and_error(values: np.ndarray) -> list[float]:
    return [float(values.mean()), float(values.std(ddof=1) / np.sqrt(values.size))]


def check_case(key, note) -> dict:
    row = {"note": key[0], "assets": key[1]}
    network = Generator.load(run_r5.MODEL).hedge_for(note)
    for number, (name, hedge) in enumerate((("engine", None), ("network", network))):
        samples, controls = [], []
        for block in range(BLOCKS):
            seed = [run_r5.SEEDS["sealed"], *key, STREAM, number, block]
            draw = classical.mirrored(classical.generator(seed))
            source = RandomSource(note, run_r5.BLOCK, draw)
            run = simulate(note, source, run_r5.BLOCK, hedge)
            payoffs = run.payoffs if hedge is None else run.payoffs - run.gain
            samples.append(classical.pair_means(payoffs))
            controls.append(classical.pair_means(run.terminal))
        own, others = block_means(np.array(samples), np.array(controls))
        row[name] = {
            "bias": mean_and_error(own - others),
            "price": mean_and_error(others),
        }
    return row


def spread(distances) -> dict:
    """Unbiased prices give a mean near 0 and a size near 1."""
    z = np.array(distances)
    return {
        "mean": float(z.mean()),
        "size": float(np.sqrt(np.mean(z**2))),
        "largest": float(np.abs(z).max()),
        "beyond_1.96": int((np.abs(z) > 1.96).sum()),
    }


def summary(rows: list[dict], prices: list[dict]) -> dict:
    audited = {(p["note"], p["assets"]): p for p in prices}
    as_run, bias_removed, fresh = [], [], []
    for row in rows:
        engine, network = row["engine"], row["network"]
        p = audited[row["note"], row["assets"]]
        gap = p["network"] - p["price"]
        error = math.hypot(p["network_error"], p["price_error"])
        (shift, shift_error), (own, own_error) = engine["bias"], network["bias"]
        as_run.append(gap / error)
        bias_removed.append(
            (gap + shift - own) / math.hypot(error, shift_error, own_error)
        )
        fresh.append(
            (network["price"][0] - engine["price"][0])
            / math.hypot(network["price"][1], engine["price"][1])
        )
    return {
        "mean_bias": {
            name: float(np.mean([row[name]["bias"][0] for row in rows]))
            for name in ("engine", "network")
        },
        "audit_as_run": spread(as_run),
        "audit_bias_removed": spread(bias_removed),
        "fresh_paths_without_the_bias": spread(fresh),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("prices", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prices = json.loads(args.prices.read_text(encoding="utf-8"))["rows"]
    cells = run_r5.cells_of("sealed", run_r5.SEALED_NOTES)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(check_case, *zip(*cells)))
    report = summary(rows, prices)
    print(json.dumps(report, indent=1))
    text = json.dumps(report | {"rows": rows}, indent=2) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

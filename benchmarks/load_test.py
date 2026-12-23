"""Load test for the pricing API: latency, goodput and refusals as load rises.

Run from the repository root:

    python benchmarks/load_test.py                         today's 4 slots
    python benchmarks/load_test.py --slots 1,2,3,4,8       compare slot counts
    python benchmarks/load_test.py --root ../other-checkout

Requests are sent on a schedule fixed in advance, whether or not earlier ones
have returned. A client that waits for each reply slows down with the server
and hides its worst latencies. For the same reason latency runs from the time
a request was due, not from when it was sent.

The server runs in its own process, and results describe the machine they ran
on. Run nothing else heavy at the same time.
"""

import argparse
import asyncio
import json
import os
import platform
import random
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, NamedTuple

# Run as a script, Python puts benchmarks/ on the path rather than the root.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx

from app.services.operations_monitoring import percentile
from unittests.helpers import PRICE_REQUEST

PRICE_PATH = "/api/v2/phoenix/price"
DEADLINE_MS = 1000
# The web app's default accuracy, and its tightest for a mixed workload.
DEFAULT_HALF_WIDTH = 0.002
TIGHT_HALF_WIDTH = 0.0005
TIGHT_EVERY = 5
CLIENT_TIMEOUT_S = 30.0
ARRIVAL_SEED = 2026
PILOT_SLOTS = 4
PILOT_CLIENTS = 8
PILOT_SECONDS = 5.0
PILOT_MULTIPLES = (0.5, 0.8, 1.0, 1.5)
SLOT_TOLERANCE = 0.05


class Sample(NamedTuple):
    latency_ms: float
    status: int | None  # None for a timeout or a connection error


def summarise(samples: list[Sample], seconds: float) -> dict[str, Any]:
    """Latency over the priced requests; shares over every request sent."""
    priced = [sample.latency_ms for sample in samples if sample.status == 200]
    on_time = sum(latency <= DEADLINE_MS for latency in priced)
    refused = sum(sample.status == 503 for sample in samples)
    return {
        "requests": len(samples),
        "p50_ms": percentile(priced, 0.50),
        "p99_ms": percentile(priced, 0.99),
        "goodput_per_s": on_time / seconds,
        "refused_share": refused / len(samples),
        "late_share": (len(priced) - on_time) / len(samples),
        "error_share": (len(samples) - len(priced) - refused) / len(samples),
    }


def choose_slots(goodput: dict[int, float]) -> int:
    """The fewest slots whose goodput is within 5% of the best."""
    enough = (1 - SLOT_TOLERANCE) * max(goodput.values())
    return min(slots for slots, value in goodput.items() if value >= enough)


def arrival_times(rate: float, seconds: float, seed: int) -> list[float]:
    """Poisson arrivals, in seconds from the start; the same for a given seed."""
    rng = random.Random(seed)
    times: list[float] = []
    now = rng.expovariate(rate)
    while now < seconds:
        times.append(now)
        now += rng.expovariate(rate)
    return times


def request_body(number: int, mix: str) -> dict[str, Any]:
    tight = mix == "mixed" and number % TIGHT_EVERY == 0
    return {
        "market": PRICE_REQUEST["market"],
        "contract": PRICE_REQUEST["contract"],
        "seed": number,
        "accuracy": {
            "half_width": TIGHT_HALF_WIDTH if tight else DEFAULT_HALF_WIDTH,
            "deadline_ms": DEADLINE_MS,
        },
    }


async def send(client: httpx.AsyncClient, number: int, mix: str, due: float) -> Sample:
    try:
        response = await client.post(PRICE_PATH, json=request_body(number, mix))
        status = response.status_code
    except httpx.HTTPError:
        status = None
    return Sample((time.perf_counter() - due) * 1000.0, status)


def new_client(url: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=url,
        timeout=CLIENT_TIMEOUT_S,
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
    )


async def offer_load(
    url: str, mix: str, rate: float, seconds: float, seed: int
) -> list[Sample]:
    """Send requests on schedule and wait for every answer."""
    async with new_client(url) as client:
        start = time.perf_counter()
        tasks = []
        for number, offset in enumerate(arrival_times(rate, seconds, seed)):
            due = start + offset
            await asyncio.sleep(max(0.0, due - time.perf_counter()))
            tasks.append(asyncio.create_task(send(client, number, mix, due)))
        return await asyncio.gather(*tasks)


async def measure_capacity(url: str, mix: str) -> float:
    """Prices per second with a fixed number of clients sending back to back."""
    stop = time.perf_counter() + PILOT_SECONDS

    async def caller(client: httpx.AsyncClient, first: int) -> int:
        priced, number = 0, first
        while time.perf_counter() < stop:
            sample = await send(client, number, mix, time.perf_counter())
            priced += sample.status == 200
            number += PILOT_CLIENTS
        return priced

    async with new_client(url) as client:
        counts = await asyncio.gather(
            *(caller(client, first) for first in range(PILOT_CLIENTS))
        )
    return sum(counts) / PILOT_SECONDS


@contextmanager
def serve(root: Path, slots: int) -> Iterator[str]:
    """Run the API from ``root`` in its own process, and always stop it."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    # The last request's store may still be open when the directory goes.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data:
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.backend:app", "--port", str(port)],
            cwd=root,
            env={
                **os.environ,
                "MAX_CONCURRENT_COMPUTE": str(slots),
                "RATE_LIMIT_PER_MINUTE": "0",
                "LOG_LEVEL": "ERROR",
                "MARKET_SNAPSHOT_STORE_FILE": str(Path(data) / "snapshots.sqlite3"),
            },
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            wait_until_ready(url, process)
            yield url
        finally:
            process.terminate()
            process.wait()


def wait_until_ready(url: str, process: subprocess.Popen) -> None:
    give_up = time.monotonic() + 30.0
    while time.monotonic() < give_up:
        if process.poll() is not None:
            raise RuntimeError(f"the server exited with code {process.returncode}")
        try:
            if httpx.get(f"{url}/health/ready").status_code == 200:
                # One priced request, so no run pays for first-use set-up.
                httpx.post(url + PRICE_PATH, json=request_body(0, "default"))
                return
        except httpx.TransportError:
            pass
        time.sleep(0.1)
    raise RuntimeError("the server was not ready within 30 seconds")


def revision(root: Path) -> str:
    return subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def median(values: list[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return statistics.median(known) if known else None


def print_table(results: list[dict[str, Any]]) -> None:
    print(
        "| Slots | Offered/s | p50 ms | p99 ms | Goodput/s | Refused | Late | Errors |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    keys = sorted({(row["slots"], row["rate"]) for row in results})
    for slots, rate in keys:
        rows = [r for r in results if (r["slots"], r["rate"]) == (slots, rate)]
        middle = {
            name: median([row[name] for row in rows])
            for name in rows[0]
            if name not in ("slots", "rate", "run")
        }
        latency = [
            "–" if middle[name] is None else f"{middle[name]:,.0f}"
            for name in ("p50_ms", "p99_ms")
        ]
        print(
            f"| {slots} | {rate:g} | {latency[0]} | {latency[1]} "
            f"| {middle['goodput_per_s']:.1f} | {middle['refused_share']:.1%} "
            f"| {middle['late_share']:.1%} | {middle['error_share']:.1%} |"
        )


def slot_scores(results: list[dict[str, Any]]) -> dict[int, float]:
    """Median over the runs of each slot count's best goodput at any rate."""
    best: dict[int, dict[int, float]] = {}
    for row in results:
        runs = best.setdefault(row["slots"], {})
        runs[row["run"]] = max(runs.get(row["run"], 0.0), row["goodput_per_s"])
    return {slots: statistics.median(runs.values()) for slots, runs in best.items()}


def numbers(kind: type) -> Any:
    return lambda text: [kind(item) for item in text.split(",")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="checkout to serve")
    parser.add_argument("--slots", type=numbers(int), default=[4])
    parser.add_argument("--rates", type=numbers(float), help="default: from a pilot")
    parser.add_argument("--mix", choices=("default", "mixed"), default="default")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--json", type=Path, help="write every run here")
    args = parser.parse_args()

    rates = args.rates
    if rates is None:
        with serve(args.root, PILOT_SLOTS) as url:
            capacity = asyncio.run(measure_capacity(url, args.mix))
        rates = [float(round(capacity * multiple)) for multiple in PILOT_MULTIPLES]

    print(
        f"{platform.platform()}, {os.cpu_count()} threads, "
        f"Python {platform.python_version()}, revision {revision(args.root)}\n"
        f"mix {args.mix}, deadline {DEADLINE_MS} ms, {args.seconds:g} s per rate, "
        f"{args.runs} run(s); each cell is the median over runs\n"
    )
    results = []
    # Whole passes over the slot counts, so a drift in the machine's speed
    # falls on all of them.
    for run in range(args.runs):
        for slots in args.slots:
            with serve(args.root, slots) as url:
                for rate in rates:
                    samples = asyncio.run(
                        offer_load(
                            url, args.mix, rate, args.seconds, ARRIVAL_SEED + run
                        )
                    )
                    results.append(
                        {
                            "slots": slots,
                            "rate": rate,
                            "run": run,
                            **summarise(samples, args.seconds),
                        }
                    )
    print_table(results)
    if len(args.slots) > 1:
        scores = slot_scores(results)
        listed = ", ".join(f"{slots}: {scores[slots]:.1f}" for slots in sorted(scores))
        print(f"\nBest goodput/s by slots: {listed}. Chosen: {choose_slots(scores)}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

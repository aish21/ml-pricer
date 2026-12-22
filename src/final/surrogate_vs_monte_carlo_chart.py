"""Draw the surrogate versus Monte Carlo report as one static SVG figure.

Each product gets a panel of error against time per price, both on log scales:
a line per Monte Carlo method through its path budgets, and the surrogate's
three serving modes at its single accuracy. No plotting dependency is needed,
and GitHub renders the result inline.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
from xml.sax.saxutils import escape

from src.final.surrogate_vs_monte_carlo import (
    DEFAULT_REPORT_PATH,
    PRODUCTION_DEFAULT_PATHS,
)

DEFAULT_FIGURE_PATH = Path("docs/figures/surrogate-vs-monte-carlo.svg")
PRODUCT_TITLES = {
    "phoenix_v3": "Phoenix autocallable",
    "barrier_reverse_convertible": "Barrier reverse convertible",
}
# First three slots of the validated categorical palette, light surface.
SERIES = {
    "pseudo_random": ("#257de0", "Pseudo-random MC"),
    "quasi_monte_carlo": ("#f47230", "Quasi-MC (Sobol)"),
    "surrogate": ("#00b894", "Surrogate"),
}
# Label and its vertical offset: the two native modes sit almost on top of each other.
SURROGATE_MODES = {
    "serving_path": ("pure Python", 20),
    "native_single_row": ("native", 20),
    "native_batch": ("native batch", -10),
}
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
PANEL_WIDTH, PANEL_HEIGHT, GAP = 430, 300, 90
LEFT, TOP, BOTTOM, RIGHT = 70, 62, 58, 110


def _ticks(low: float, high: float, steps: Sequence[float]) -> list[float]:
    """Log-axis ticks at ``steps`` times each power of ten inside the range."""
    values = []
    for exponent in range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1):
        values.extend(step * 10.0**exponent for step in steps)
    return [value for value in values if low <= value <= high]


def _number(value: float) -> str:
    return f"{value:g}"


class _Axes:
    def __init__(
        self, x_range: tuple[float, float], y_range: tuple[float, float], left: float
    ):
        self.x_range, self.y_range, self.left = x_range, y_range, left

    def x(self, value: float) -> float:
        low, high = (math.log10(v) for v in self.x_range)
        return self.left + (math.log10(value) - low) / (high - low) * PANEL_WIDTH

    def y(self, value: float) -> float:
        low, high = (math.log10(v) for v in self.y_range)
        return TOP + (high - math.log10(value)) / (high - low) * PANEL_HEIGHT


def _text(
    x: float,
    y: float,
    content: str,
    *,
    size: int = 12,
    fill: str = TEXT,
    anchor: str = "start",
    weight: str = "normal",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{escape(content)}</text>'
    )


def _panel(product: str, result: Mapping[str, Any], axes: _Axes) -> list[str]:
    parts = []
    bottom = TOP + PANEL_HEIGHT
    for tick in _ticks(*axes.x_range, (1, 10)):
        x = axes.x(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{TOP}" x2="{x:.1f}" y2="{bottom}" stroke="{GRID}"/>'
        )
        parts.append(
            _text(x, bottom + 18, f"{_number(tick)}", fill=MUTED, anchor="middle")
        )
    for tick in _ticks(*axes.y_range, (1, 2, 5)):
        y = axes.y(tick)
        parts.append(
            f'<line x1="{axes.left}" y1="{y:.1f}" x2="{axes.left + PANEL_WIDTH}" y2="{y:.1f}" stroke="{GRID}"/>'
        )
        parts.append(
            _text(axes.left - 8, y + 4, _number(tick), fill=MUTED, anchor="end")
        )
    parts.append(
        _text(
            axes.left,
            TOP - 14,
            PRODUCT_TITLES.get(product, product),
            size=14,
            weight="bold",
        )
    )

    surrogate = result["surrogate"]
    mae = surrogate["accuracy"]["mae"]["estimate"]
    colour, name = SERIES["surrogate"]
    y = axes.y(mae)
    parts.append(
        f'<line x1="{axes.left}" y1="{y:.1f}" x2="{axes.left + PANEL_WIDTH}" y2="{y:.1f}" '
        f'stroke="{colour}" stroke-width="1" stroke-dasharray="4 4"/>'
    )
    for mode, (label, offset) in SURROGATE_MODES.items():
        x = axes.x(surrogate["time_ms"][mode]["p50"])
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colour}" stroke="{SURFACE}" stroke-width="2"/>'
        )
        parts.append(_text(x, y + offset, label, size=11, fill=MUTED, anchor="middle"))
    parts.append(
        _text(
            axes.left + PANEL_WIDTH - 4,
            y - 8,
            f"{name} (MAE {mae:.4f})",
            size=11,
            anchor="end",
        )
    )

    for method, summary in result["monte_carlo"].items():
        colour, name = SERIES[method]
        rows = summary["budgets"]
        points = [
            (axes.x(r["time_ms"]["p50"]), axes.y(r["accuracy"]["mae"]["estimate"]))
            for r in rows
        ]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        parts.append(
            f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="2"/>'
        )
        for (x, y), row in zip(points, rows):
            default = (
                method == "pseudo_random" and row["paths"] == PRODUCTION_DEFAULT_PATHS
            )
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6 if default else 4}" fill="{SURFACE if default else colour}" '
                f'stroke="{colour if default else SURFACE}" stroke-width="2"/>'
            )
            if default:
                parts.append(
                    _text(x + 9, y - 6, "production default", size=11, fill=MUTED)
                )
        first, last = points[0], points[-1]
        parts.append(
            _text(
                first[0] - 8,
                first[1] + 4,
                f"{rows[0]['paths']:,}",
                size=11,
                fill=MUTED,
                anchor="end",
            )
        )
        parts.append(
            _text(
                last[0] + 8,
                last[1] + 4,
                f"{rows[-1]['paths']:,} paths",
                size=11,
                fill=MUTED,
            )
        )
        parts.append(_text(last[0] + 8, last[1] - 10, name, size=11))
    return parts


def render(report: Mapping[str, Any]) -> str:
    products = report["products"]
    times, errors = [], []
    for result in products.values():
        surrogate = result["surrogate"]
        times += [t["p50"] for t in surrogate["time_ms"].values()]
        errors.append(surrogate["accuracy"]["mae"]["estimate"])
        for summary in result["monte_carlo"].values():
            times += [r["time_ms"]["p50"] for r in summary["budgets"]]
            errors += [r["accuracy"]["mae"]["estimate"] for r in summary["budgets"]]
    x_range = (min(times) / 3.0, max(times) * 3.0)
    y_range = (min(errors) / 1.5, max(errors) * 1.5)

    order = [p for p in PRODUCT_TITLES if p in products]
    order += [p for p in products if p not in PRODUCT_TITLES]
    width = LEFT + len(order) * (PANEL_WIDTH + GAP) - GAP + RIGHT
    height = TOP + PANEL_HEIGHT + BOTTOM + 24
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
        _text(
            LEFT,
            22,
            "Error against cost per price: the surrogate versus Monte Carlo",
            size=15,
            weight="bold",
        ),
    ]
    for index, product in enumerate(order):
        axes = _Axes(x_range, y_range, LEFT + index * (PANEL_WIDTH + GAP))
        parts += _panel(product, products[product], axes)
    parts.append(
        _text(
            width / 2,
            height - 14,
            "Time per price, single-threaded (ms, log scale)",
            fill=MUTED,
            anchor="middle",
        )
    )
    reference_paths = next(iter(products.values()))["reference"]["paths_per_case"]
    parts.append(
        f'<text transform="translate(18 {TOP + PANEL_HEIGHT / 2}) rotate(-90)" font-size="12" '
        f'fill="{MUTED}" text-anchor="middle">'
        f"MAE against the {reference_paths:,}-path reference (log scale)</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_FIGURE_PATH)
    args = parser.parse_args(argv)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

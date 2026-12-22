from typing import Any, Mapping


def compact_nonzero_shock(
    *,
    spot_pct: float,
    rate_parallel_bps: float,
    dividend_parallel_bps: float,
    volatility_parallel_abs: float,
    segment_shock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a concise API shock payload from Streamlit controls."""
    shock: dict[str, Any] = {}
    for name, value in {
        "spot_pct": spot_pct,
        "rate_parallel_bps": rate_parallel_bps,
        "dividend_parallel_bps": dividend_parallel_bps,
        "volatility_parallel_abs": volatility_parallel_abs,
    }.items():
        numeric = float(value)
        if numeric != 0.0:
            shock[name] = numeric
    if segment_shock:
        item = {"segment_index": int(segment_shock["segment_index"])}
        for name in ("rate_bps", "dividend_bps", "volatility_abs"):
            numeric = float(segment_shock.get(name, 0.0))
            if numeric != 0.0:
                item[name] = numeric
        if len(item) > 1:
            shock["segment_shocks"] = [item]
    return shock

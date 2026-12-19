"""Locate contractual event times on a simulation time grid."""

from __future__ import annotations

import numpy as np

# Event times are produced by different arithmetic than grid times (for example
# ``T * i / n`` versus ``linspace``), so equal times can differ by a few ULPs.
EVENT_TIME_TOLERANCE_YEARS = 1e-10


def locate_event_indices(
    path_times: np.ndarray,
    event_times: np.ndarray,
    *,
    label: str = "event",
    tolerance: float = EVENT_TIME_TOLERANCE_YEARS,
) -> list[int]:
    """Return the grid index of every event time, or raise ``ValueError``.

    ``np.searchsorted`` alone returns the next grid point when the grid value is
    one ULP below the event time, so both neighbours are checked.
    """
    grid = np.asarray(path_times, dtype=np.float64)
    indices: list[int] = []
    for event_time in np.asarray(event_times, dtype=np.float64):
        position = int(np.searchsorted(grid, event_time))
        candidates = [
            index for index in (position - 1, position) if 0 <= index < len(grid)
        ]
        best = min(
            candidates,
            key=lambda index: abs(float(grid[index]) - float(event_time)),
            default=None,
        )
        if best is None or abs(float(grid[best]) - float(event_time)) > tolerance:
            raise ValueError(f"every {label} time must be present in the path grid")
        indices.append(best)
    return indices

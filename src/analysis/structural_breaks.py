"""Detect when an engine's behaviour changes."""

from __future__ import annotations

import numpy as np


def find_breaks(series: np.ndarray, min_segment: int = 10) -> list[int]:
    """Positions where a new segment starts, found with the PELT algorithm.

    It detects changes in mean or variance (RBF cost) with a log(n) penalty.
    """
    import ruptures

    if len(series) < 2 * min_segment:
        return []
    ends = ruptures.Pelt(model="rbf", min_size=min_segment, jump=1).fit_predict(
        np.asarray(series, dtype=np.float64).reshape(-1, 1), pen=np.log(len(series))
    )
    return [int(end) for end in ends[:-1]]

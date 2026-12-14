"""Filter and window settings for the processing engine.

All processing happens in memory. The stored recording file is opened
read-only and is never written to.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

Normalisation = Literal["none", "zscore", "robust"]

# Fixed frequency bands used for window features. A band is skipped when it
# starts at or above the Nyquist frequency of the recording.
BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


class ProcessingError(Exception):
    """A request that cannot run on this recording. Carries a user message."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class ProcessingConfig(BaseModel):
    low_cut: float = 0.5
    high_cut: float = 40.0
    notch_freq: float | None = None
    normalisation: Normalisation = "none"

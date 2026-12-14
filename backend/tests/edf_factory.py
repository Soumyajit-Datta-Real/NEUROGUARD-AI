"""Write a small, valid EDF file for tests.

EDF header layout: a 256-byte main header, then the signal header fields
grouped by field and repeated for every signal (all labels, then all
transducers, and so on). The sample data follows, interleaved per signal
inside each data record. MNE-Python reads headers this way, so the writer does
too. No external writer library is needed.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

PHYSICAL_MIN = -200.0
PHYSICAL_MAX = 200.0
DIGITAL_MIN = -32768
DIGITAL_MAX = 32767


def _field(value: object, width: int) -> bytes:
    text = str(value)
    if len(text) > width:
        text = text[:width]
    return text.ljust(width).encode("latin-1")


def write_edf(
    path: Path,
    *,
    channels: tuple[str, ...] = ("Fp1-F7", "Fp2-F8", "C3-P3", "C4-P4"),
    sampling_frequency: float = 256.0,
    duration_seconds: float = 4.0,
    seed: int = 7,
) -> Path:
    rng = np.random.default_rng(seed)
    samples_per_channel = int(round(sampling_frequency * duration_seconds))
    n_signals = len(channels)
    header_bytes = 256 * (n_signals + 1)

    main_header = b"".join(
        [
            _field("0", 8),
            _field("X X X X", 80),
            _field("Startdate X X X X", 80),
            _field("01.01.26", 8),
            _field("12.00.00", 8),
            _field(str(header_bytes), 8),
            _field("EDF+C", 44),
            _field("1", 8),
            _field(f"{duration_seconds:.3f}", 8),
            _field(str(n_signals), 4),
        ]
    )

    def repeated(text: object, width: int) -> bytes:
        return b"".join(_field(text, width) for _ in channels)

    signal_headers = b"".join(
        [
            b"".join(_field(name, 16) for name in channels),  # label
            repeated("AgAgCl electrode", 80),  # transducer
            repeated("uV", 8),  # physical dimension
            repeated(f"{PHYSICAL_MIN:.3f}", 8),  # physical minimum
            repeated(f"{PHYSICAL_MAX:.3f}", 8),  # physical maximum
            repeated(DIGITAL_MIN, 8),  # digital minimum
            repeated(DIGITAL_MAX, 8),  # digital maximum
            repeated("HP:0.1Hz LP:70Hz", 80),  # prefiltering
            repeated(samples_per_channel, 8),  # samples per data record
            repeated("", 32),  # reserved
        ]
    )

    t = np.arange(samples_per_channel) / sampling_frequency
    data = b""
    for index in range(n_signals):
        microvolts = 20.0 * np.sin(2 * math.pi * (8 + index) * t)
        microvolts = microvolts + rng.normal(0, 2.0, samples_per_channel)
        scaled = (microvolts - PHYSICAL_MIN) / (PHYSICAL_MAX - PHYSICAL_MIN) * (
            DIGITAL_MAX - DIGITAL_MIN
        ) + DIGITAL_MIN
        data += np.clip(np.round(scaled), DIGITAL_MIN, DIGITAL_MAX).astype("<i2").tobytes()

    path.write_bytes(main_header + signal_headers + data)
    return path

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


def _annotation_tal(onset: float, duration: float, description: str) -> bytes:
    text = f"+{onset:g}".encode("ascii")
    if duration > 0:
        text += b"\x15" + f"{duration:g}".encode("ascii")
    return text + b"\x14" + description.encode("ascii", errors="replace") + b"\x14\x00"


def write_edf(
    path: Path,
    *,
    channels: tuple[str, ...] = ("Fp1-F7", "Fp2-F8", "C3-P3", "C4-P4"),
    sampling_frequency: float = 256.0,
    duration_seconds: float = 4.0,
    seed: int = 7,
    annotations: tuple[tuple[float, float, str], ...] = (),
) -> Path:
    rng = np.random.default_rng(seed)
    samples_per_channel = int(round(sampling_frequency * duration_seconds))
    has_annotations = len(annotations) > 0
    n_signals = len(channels) + (1 if has_annotations else 0)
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

    annotation_bytes = b""
    annotation_samples = 0
    if has_annotations:
        tal_parts = [b"+0\x14\x14\x00"]
        for onset, duration, description in sorted(annotations, key=lambda item: item[0]):
            tal_parts.append(_annotation_tal(float(onset), float(duration), description))
        annotation_bytes = b"".join(tal_parts)
        annotation_samples = (len(annotation_bytes) + 17) // 2
        if len(annotation_bytes) % 2:
            annotation_bytes += b"\x00"
        annotation_bytes += b"\x00" * (annotation_samples * 2 - len(annotation_bytes))

    def grouped(values: list[object], width: int) -> bytes:
        return b"".join(_field(value, width) for value in values)

    labels: list[object] = list(channels)
    transducers: list[object] = ["AgAgCl electrode"] * len(channels)
    dimensions: list[object] = ["uV"] * len(channels)
    physical_min: list[object] = [f"{PHYSICAL_MIN:.3f}"] * len(channels)
    physical_max: list[object] = [f"{PHYSICAL_MAX:.3f}"] * len(channels)
    digital_min: list[object] = [DIGITAL_MIN] * len(channels)
    digital_max: list[object] = [DIGITAL_MAX] * len(channels)
    prefiltering: list[object] = ["HP:0.1Hz LP:70Hz"] * len(channels)
    samples: list[object] = [samples_per_channel] * len(channels)
    reserved: list[object] = [""] * len(channels)
    if has_annotations:
        # EDF+ annotation channel: label, no unit, -1..1 physical range.
        labels.append("EDF Annotations")
        transducers.append("")
        dimensions.append("")
        physical_min.append("-1")
        physical_max.append("1")
        digital_min.append(DIGITAL_MIN)
        digital_max.append(DIGITAL_MAX)
        prefiltering.append("")
        samples.append(annotation_samples)
        reserved.append("")

    signal_headers = b"".join(
        [
            grouped(labels, 16),
            grouped(transducers, 80),
            grouped(dimensions, 8),
            grouped(physical_min, 8),
            grouped(physical_max, 8),
            grouped(digital_min, 8),
            grouped(digital_max, 8),
            grouped(prefiltering, 80),
            grouped(samples, 8),
            grouped(reserved, 32),
        ]
    )

    t = np.arange(samples_per_channel) / sampling_frequency
    data = b""
    for index in range(len(channels)):
        microvolts = 20.0 * np.sin(2 * math.pi * (8 + index) * t)
        microvolts = microvolts + rng.normal(0, 2.0, samples_per_channel)
        scaled = (microvolts - PHYSICAL_MIN) / (PHYSICAL_MAX - PHYSICAL_MIN) * (
            DIGITAL_MAX - DIGITAL_MIN
        ) + DIGITAL_MIN
        data += np.clip(np.round(scaled), DIGITAL_MIN, DIGITAL_MAX).astype("<i2").tobytes()
    if has_annotations:
        data += annotation_bytes

    path.write_bytes(main_header + signal_headers + data)
    return path

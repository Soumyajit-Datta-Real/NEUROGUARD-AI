"""Subject-wise split for model training.

All recordings of one subject stay in one partition. The split is saved next to
the checkpoint so a run can be repeated exactly.
"""

from __future__ import annotations

import random
from typing import Iterable, Sequence


def subject_split(
    subjects: Iterable[str],
    *,
    seed: int = 42,
    fractions: Sequence[float] = (0.8, 0.1, 0.1),
) -> dict:
    unique = sorted({str(subject) for subject in subjects})
    if not unique:
        raise ValueError("No subjects were given.")
    if len(fractions) != 3 or any(value < 0 for value in fractions):
        raise ValueError("Fractions must be three non-negative numbers.")
    total = sum(fractions)
    if abs(total - 1.0) > 1e-6:
        raise ValueError("Fractions must add up to 1.")

    shuffled = unique[:]
    random.Random(seed).shuffle(shuffled)
    count = len(shuffled)
    n_train = int(round(count * fractions[0]))
    n_validation = int(round(count * fractions[1]))

    if count >= 3:
        n_train = min(max(n_train, 1), count - 2)
        n_validation = min(max(n_validation, 1), count - n_train - 1)
    else:
        n_train = count
        n_validation = 0

    train = sorted(shuffled[:n_train])
    validation = sorted(shuffled[n_train : n_train + n_validation])
    test = sorted(shuffled[n_train + n_validation :])

    if set(train) & set(validation) or set(train) & set(test) or set(validation) & set(test):
        raise ValueError("Subject split overlaps between partitions.")
    if sorted(train + validation + test) != unique:
        raise ValueError("Subject split does not cover every subject.")

    return {
        "seed": seed,
        "fractions": list(fractions),
        "counts": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "train": train,
        "validation": validation,
        "test": test,
    }

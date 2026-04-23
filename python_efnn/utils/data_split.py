"""Data splitting utilities ported from Utilitary/ordered_test_train.m."""

from __future__ import annotations

import numpy as np


def ordered_test_train(d, frac: float):
    if frac <= 0 or frac >= 1:
        raise ValueError("frac must be in (0, 1)")

    n = int(round(1.0 / frac))
    train_idx = []
    test_idx = []
    for i in range(1, np.asarray(d).shape[0] + 1):
        if i % n == 0:
            test_idx.append(i - 1)  # python index
        else:
            train_idx.append(i - 1)
    return np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int)

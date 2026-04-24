"""Binary/decimal conversion helpers ported from Utilitary/de2bi.m and bi2de.m."""

from __future__ import annotations

import numpy as np


Array = np.ndarray


def de2bi(d: Array, n: int | None = None, p: int = 2, flg: str = "right-msb") -> Array:
    d = np.asarray(d)
    if d.ndim == 0:
        d = d.reshape(1)
    d = d.reshape(-1)

    if p != 2:
        raise NotImplementedError("Only base 2 is supported.")

    if n is None:
        mx = int(np.max(d)) if d.size else 0
        n = 1 if mx <= 0 else int(np.floor(np.log2(mx)) + 1)

    b = np.zeros((d.size, n), dtype=int)
    for i, val in enumerate(d.astype(int)):
        for bit in range(n):
            b[i, bit] = (val >> bit) & 1

    if flg == "left-msb":
        b = np.fliplr(b)
    elif flg != "right-msb":
        raise ValueError("Invalid flag. Use 'right-msb' or 'left-msb'.")
    return b


def bi2de(b: Array, p: int = 2, flag: str = "right-msb") -> Array:
    b = np.asarray(b)
    if b.ndim == 1:
        b = b.reshape(1, -1)

    if not np.isfinite(b).all() or np.any(b < 0) or np.any(np.floor(b) != b):
        raise ValueError("Input must contain finite non-negative integers.")

    if int(p) != p or p < 2:
        raise ValueError("Source base must be an integer >= 2.")

    if np.max(b) > p - 1:
        raise ValueError("Elements are larger than the base can represent.")

    if flag == "left-msb":
        b = b[:, ::-1]
    elif flag != "right-msb":
        raise ValueError("Invalid flag. Use 'right-msb' or 'left-msb'.")

    pow_vec = (p ** np.arange(b.shape[1])).astype(float)
    d = b.astype(float) @ pow_vec
    return d

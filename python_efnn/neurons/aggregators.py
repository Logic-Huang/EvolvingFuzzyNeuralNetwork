"""Exact neuron aggregation functions ported from MATLAB Neurons/*.m."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .operators import (
    s_norm,
    t_norm,
    uninorma,
    nullnorma,
    nuninorma,
    nulluninorm,
    twouninullnorm,
    twonulluninorm,
)


def _transform_h(x: np.ndarray, w: np.ndarray, g: float) -> np.ndarray:
    return w * x + (1.0 - w) * g


def unineuron(x: Sequence[float], w: Sequence[float], g: float) -> float:
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    h = _transform_h(x, w, g)
    y = float(g)
    for hi in h:
        y = uninorma(y, float(hi), float(g))
    return y


def nullneuron(x: Sequence[float], w: Sequence[float], g: float) -> float:
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    h = _transform_h(x, w, g)
    y = float(g)
    for hi in h:
        y = nullnorma(y, float(hi), float(g))
    return y


def andneuron(x: Sequence[float], w: Sequence[float]) -> float:
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    h = np.array([s_norm(float(xi), float(wi)) for xi, wi in zip(x, w)], dtype=float)
    return float(np.prod(h))


def orneuron(x: Sequence[float], w: Sequence[float]) -> float:
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    h = np.array([t_norm(float(xi), float(wi)) for xi, wi in zip(x, w)], dtype=float)
    return float(1.0 - np.prod(1.0 - h))


def uninullneuron(x: Sequence[float], w: Sequence[float], g: float, g2: float, z: float) -> float:
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    h = _transform_h(x, w, z)
    y = float(z)
    for hi in h:
        y = nuninorma(y, float(hi), float(g), float(g2), float(z))
    return y


def nullunineuron(x: Sequence[float], w: Sequence[float], g: float, g2: float, z: float) -> float:
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    h = _transform_h(x, w, z)
    y = float(z)
    for hi in h:
        y = nulluninorm(y, float(hi), float(g), float(g2), float(z))
    return y


def twonullunineuron(x: Sequence[float], w: Sequence[float], g: float, g2: float) -> float:
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    h = _transform_h(x, w, g)
    y = float(g)
    for hi in h:
        y = twonulluninorm(y, float(hi), float(g), float(g2))
    return y


def twouninullneuron(x: Sequence[float], w: Sequence[float], g: float, g2: float) -> float:
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    h = _transform_h(x, w, g)
    y = float(g)
    for hi in h:
        y = twouninullnorm(y, float(hi), float(g), float(g2))
    return y

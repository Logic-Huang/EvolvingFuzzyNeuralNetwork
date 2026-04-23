"""Exact fuzzy operators ported from MATLAB Neurons/*.m."""

from __future__ import annotations

import numpy as np


EPS = 1e-12


def t_norm(a: float, b: float) -> float:
    return float(a * b)


def s_norm(a: float, b: float) -> float:
    return float(a + b - a * b)


def uninorma(x: float, y: float, g: float) -> float:
    if x < g and y < g:
        gg = g if abs(g) > EPS else EPS
        return float(g * t_norm(x / gg, y / gg))
    if x > g and y > g:
        den = (1.0 - g) if abs(1.0 - g) > EPS else EPS
        return float(g + (1.0 - g) * s_norm((x - g) / den, (y - g) / den))
    return float(min(x, y) if g > 0.5 else max(x, y))


def nullnorma(x: float, y: float, u: float) -> float:
    if x < u and y < u:
        uu = u if abs(u) > EPS else EPS
        return float(u * s_norm(x / uu, y / uu))
    if x > u and y > u:
        den = (1.0 - u) if abs(1.0 - u) > EPS else EPS
        return float(u + (1.0 + u) * t_norm((x - u) / den, (y - u) / den))
    return float(min(x, y) if u > 0.5 else max(x, y))


def nuninorma(x: float, y: float, g1: float, g2: float, z: float) -> float:
    if x <= z and y < z:
        zz = z if abs(z) > EPS else EPS
        return float(z * uninorma(x / zz, y / zz, g1 / zz))
    if x > z and y > z:
        den = (1.0 - z) if abs(1.0 - z) > EPS else EPS
        return float(z + (1.0 - z) * uninorma((x - z) / den, (y - z) / den, (g2 - z) / den))
    return float(min(x, y) if z > 0.5 else max(x, y))


def nulluninorm(x: float, y: float, g1: float, g2: float, z: float) -> float:
    if x <= z and y < z:
        zz = z if abs(z) > EPS else EPS
        return float(z * nullnorma(x / zz, y / zz, g1 / zz))
    if x > z and y >= z:
        den = (1.0 - z) if abs(1.0 - z) > EPS else EPS
        return float(z + (1.0 - z) * nullnorma((x - z) / den, (y - z) / den, (g2 - z) / den))
    if x <= z and y < z and x <= g2 and y <= g2:
        return float(z)
    if x == 1 or y == 1:
        return 1.0
    if x > 1 or y > 1:
        return 1.0
    return float(max(x, y))


def twouninullnorm(x: float, y: float, e: float, u: float) -> float:
    if (x > e and x <= 1) and (y > e and y <= 1):
        return 0.0
    if (x >= u and x <= e) and (y >= u and y <= e):
        return float(max(x, y))
    if ((x >= 0 and x < u and y >= u and y <= e) or
        (x >= u and x <= e and y >= 0 and y < u) or
        (x > 0 and x < u and y > 0 and y < u)):
        return float(u)
    return float(min(x, y))


def twonulluninorm(x: float, y: float, e: float, u: float) -> float:
    if (x > e and x <= 1) and (y > e and y <= 1):
        return 1.0
    if (x >= u and x <= e) and (y >= u and y <= e):
        return float(min(x, y))
    if ((x >= 0 and x < u and y >= u and y <= e) or
        (x >= u and x <= e and y >= 0 and y < u) or
        (x > 0 and x < u and y > 0 and y < u)):
        return float(u)
    return float(max(x, y))

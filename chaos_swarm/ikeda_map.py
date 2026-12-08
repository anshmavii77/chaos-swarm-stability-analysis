"""Ikeda map (laser-in-a-ring-cavity model), written with z = x + iy:

    t = 0.4 - 6 / (1 + |z|^2),   z_{n+1} = 1 + u z_n exp(i t)

Chaotic for u = 0.9 (strange attractor with a spiral structure).
"""
from __future__ import annotations

import math

import numpy as np

U = 0.9


def ikeda_step(x, y, u: float = U):
    t = 0.4 - 6.0 / (1.0 + x * x + y * y)
    c, s = np.cos(t), np.sin(t)
    return 1.0 + u * (x * c - y * s), u * (x * s + y * c)


def ikeda_orbit(x0: float = 0.1, y0: float = 0.1, u: float = U, n_steps: int = 5000, transient: int = 200):
    x, y = float(x0), float(y0)
    for _ in range(transient):
        x, y = ikeda_step(x, y, u)
    xs, ys = np.empty(n_steps), np.empty(n_steps)
    for i in range(n_steps):
        xs[i], ys[i] = x, y
        x, y = ikeda_step(x, y, u)
    return xs, ys


def ikeda_ensemble(x0s, y0s, u: float = U, n_steps: int = 300, transient: int = 0):
    """Many orbits at once -> (xs, ys), each of shape (n_steps, k)."""
    x = np.array(x0s, dtype=float).ravel()
    y = np.array(y0s, dtype=float).ravel()
    for _ in range(transient):
        x, y = ikeda_step(x, y, u)
    xs, ys = np.empty((n_steps, x.size)), np.empty((n_steps, x.size))
    for i in range(n_steps):
        xs[i], ys[i] = x, y
        x, y = ikeda_step(x, y, u)
    return xs, ys


def ikeda_lyapunov(u: float = U, n_steps: int = 40_000, transient: int = 500, d0: float = 1e-9) -> float:
    """Largest Lyapunov exponent (Benettin two-trajectory method with renormalisation)."""
    x, y = 0.1, 0.1
    for _ in range(transient):
        x, y = ikeda_step(x, y, u)
    x2, y2 = x + d0, y
    total = 0.0
    for _ in range(n_steps):
        x, y = ikeda_step(x, y, u)
        x2, y2 = ikeda_step(x2, y2, u)
        dx, dy = x2 - x, y2 - y
        d = math.hypot(dx, dy)
        total += math.log(d / d0)
        x2, y2 = x + d0 * dx / d, y + d0 * dy / d
    return total / n_steps

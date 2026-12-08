"""Hénon map  x_{n+1} = 1 - a x_n^2 + y_n,  y_{n+1} = b x_n : orbits, Lyapunov spectrum, bifurcations."""
from __future__ import annotations

import math

import numpy as np


def henon_step(x, y, a: float = 1.4, b: float = 0.3):
    return 1.0 - a * x * x + y, b * x


def henon_orbit(
    x0: float = 0.1, y0: float = 0.1, a: float = 1.4, b: float = 0.3, n_steps: int = 5000, transient: int = 200
) -> tuple[np.ndarray, np.ndarray]:
    """Single orbit (xs, ys), each of length ``n_steps``, after discarding ``transient`` iterations."""
    x, y = float(x0), float(y0)
    for _ in range(transient):
        x, y = henon_step(x, y, a, b)
    xs, ys = np.empty(n_steps), np.empty(n_steps)
    for i in range(n_steps):
        xs[i], ys[i] = x, y
        x, y = henon_step(x, y, a, b)
    return xs, ys


def henon_ensemble(x0s, y0s, a: float = 1.4, b: float = 0.3, n_steps: int = 300, transient: int = 0):
    """Many orbits at once -> (xs, ys), each of shape (n_steps, k)."""
    x = np.array(x0s, dtype=float).ravel()
    y = np.array(y0s, dtype=float).ravel()
    for _ in range(transient):
        x, y = henon_step(x, y, a, b)
    xs, ys = np.empty((n_steps, x.size)), np.empty((n_steps, x.size))
    for i in range(n_steps):
        xs[i], ys[i] = x, y
        x, y = henon_step(x, y, a, b)
    return xs, ys


def henon_lyapunov(a: float = 1.4, b: float = 0.3, n_steps: int = 50_000, transient: int = 500) -> tuple[float, float]:
    """Lyapunov spectrum (λ1, λ2) via tangent-vector evolution with renormalisation.

    Uses det(J) = -b, so λ1 + λ2 = ln|b| exactly; λ2 is derived from that identity.
    """
    x, y = 0.1, 0.1
    for _ in range(transient):
        x, y = henon_step(x, y, a, b)
    vx, vy, total = 1.0, 0.0, 0.0
    for _ in range(n_steps):
        vx, vy = -2.0 * a * x * vx + vy, b * vx
        norm = math.hypot(vx, vy)
        if norm == 0.0 or not math.isfinite(norm):
            return float("nan"), float("nan")
        total += math.log(norm)
        vx, vy = vx / norm, vy / norm
        x, y = henon_step(x, y, a, b)
    l1 = total / n_steps
    return l1, math.log(abs(b)) - l1


def kaplan_yorke_dimension(l1: float, l2: float) -> float:
    """Kaplan–Yorke dimension for a 2D map with λ1 > 0 > λ2 and λ1 + λ2 < 0."""
    return 1.0 + l1 / abs(l2)


def henon_bifurcation(
    a_min: float = 0.2, a_max: float = 1.4, n_a: int = 1500, b: float = 0.3, n_iter: int = 1000, n_keep: int = 120
) -> tuple[np.ndarray, np.ndarray]:
    """Flattened (a, x) samples of the asymptotic dynamics for a bifurcation diagram."""
    a = np.linspace(a_min, a_max, n_a)
    x, y = np.zeros_like(a), np.zeros_like(a)
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(n_iter - n_keep):
            x, y = henon_step(x, y, a, b)
        xs = []
        for _ in range(n_keep):
            x, y = henon_step(x, y, a, b)
            xs.append(x.copy())
    A, X = np.tile(a, n_keep), np.concatenate(xs)
    ok = np.isfinite(X) & (np.abs(X) < 5)
    return A[ok], X[ok]


def henon_sensitivity(delta: float = 1e-6, a: float = 1.4, b: float = 0.3, n_steps: int = 60) -> dict:
    """Run two orbits that start ``delta`` apart in x and measure how fast they separate.

    Returns the Euclidean separation, a Lyapunov estimate fitted on the exponential-growth phase,
    and the first step at which the separation exceeds 0.1.
    """
    x1, y1 = henon_orbit(0.1, 0.1, a, b, n_steps, 0)
    x2, y2 = henon_orbit(0.1 + delta, 0.1, a, b, n_steps, 0)
    dist = np.hypot(x1 - x2, y1 - y2)
    idx = np.flatnonzero(dist > 0.05)
    grow_end = int(idx[0]) if idx.size else n_steps
    slope = np.polyfit(np.arange(grow_end), np.log(dist[:grow_end]), 1)[0] if grow_end > 3 else float("nan")
    over = np.flatnonzero(dist > 0.1)
    return {
        "x1": x1, "x2": x2, "distance": dist,
        "lyapunov_estimate": float(slope), "grow_end": grow_end,
        "divergence_step": int(over[0]) if over.size else None,
    }

"""Logistic map  x_{n+1} = r x_n (1 - x_n): orbits, Lyapunov exponents, bifurcation data."""
from __future__ import annotations

import numpy as np

R_ACCUMULATION = 3.569945672  # Feigenbaum point: onset of chaos via period doubling


def logistic_step(x, r):
    return r * x * (1.0 - x)


def logistic_orbit(x0: float = 0.2, r: float = 3.9, n_steps: int = 200, transient: int = 0) -> np.ndarray:
    """Single orbit of length ``n_steps`` (starting after ``transient`` discarded iterations)."""
    x = float(x0)
    for _ in range(transient):
        x = logistic_step(x, r)
    xs = np.empty(n_steps)
    for i in range(n_steps):
        xs[i] = x
        x = logistic_step(x, r)
    return xs


def logistic_ensemble(x0s, r: float = 3.9, n_steps: int = 300, transient: int = 100) -> np.ndarray:
    """Many independent orbits at once -> array of shape (n_steps, k)."""
    x = np.array(x0s, dtype=float).ravel()
    for _ in range(transient):
        x = logistic_step(x, r)
    out = np.empty((n_steps, x.size))
    for i in range(n_steps):
        out[i] = x
        x = logistic_step(x, r)
    return out


def logistic_lyapunov(r, x0: float = 0.2, n_steps: int = 5000, transient: int = 1000):
    """Lyapunov exponent  <ln|f'(x)|>,  f'(x) = r(1-2x).  Vectorised: ``r`` may be an array."""
    r_arr = np.asarray(r, dtype=float)
    x = np.full(r_arr.shape, float(x0))
    for _ in range(transient):
        x = logistic_step(x, r_arr)
    acc = np.zeros(r_arr.shape)
    for _ in range(n_steps):
        acc += np.log(np.maximum(np.abs(r_arr * (1.0 - 2.0 * x)), 1e-300))
        x = logistic_step(x, r_arr)
    out = acc / n_steps
    return float(out) if out.ndim == 0 else out


def logistic_bifurcation(
    r_min: float = 2.5, r_max: float = 4.0, n_r: int = 2000, n_iter: int = 800, n_keep: int = 200
) -> tuple[np.ndarray, np.ndarray]:
    """Return flattened (r, x) samples of the asymptotic dynamics for a bifurcation diagram."""
    r = np.linspace(r_min, r_max, n_r)
    x = np.full_like(r, 0.2)
    for _ in range(n_iter - n_keep):
        x = logistic_step(x, r)
    xs = []
    for _ in range(n_keep):
        x = logistic_step(x, r)
        xs.append(x.copy())
    return np.tile(r, n_keep), np.concatenate(xs)


def logistic_sensitivity(r: float = 3.9, x0: float = 0.2, delta: float = 1e-9, n_steps: int = 80):
    """Two orbits starting ``delta`` apart -> (orbit_a, orbit_b, |difference|)."""
    a = logistic_orbit(x0, r, n_steps)
    b = logistic_orbit(x0 + delta, r, n_steps)
    return a, b, np.abs(a - b)

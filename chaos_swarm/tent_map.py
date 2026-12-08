"""Tent map  x_{n+1} = mu * min(x_n, 1 - x_n).  Chaotic for mu > 1; |f'| = mu everywhere so λ = ln(mu).

mu = 2 is numerically degenerate in floating point (the orbit collapses to 0 after ~53 steps),
so the default is mu = 1.99, which stays chaotic and has an essentially flat power spectrum.
"""
from __future__ import annotations

import numpy as np

MU = 1.99


def tent_step(x, mu: float = MU):
    return mu * np.minimum(x, 1.0 - x)


def tent_orbit(x0: float = 0.2, mu: float = MU, n_steps: int = 200, transient: int = 0) -> np.ndarray:
    x = float(x0)
    for _ in range(transient):
        x = tent_step(x, mu)
    xs = np.empty(n_steps)
    for i in range(n_steps):
        xs[i] = x
        x = tent_step(x, mu)
    return xs


def tent_ensemble(x0s, mu: float = MU, n_steps: int = 300, transient: int = 100) -> np.ndarray:
    """Many orbits at once -> shape (n_steps, k)."""
    x = np.array(x0s, dtype=float).ravel()
    for _ in range(transient):
        x = tent_step(x, mu)
    out = np.empty((n_steps, x.size))
    for i in range(n_steps):
        out[i] = x
        x = tent_step(x, mu)
    return out


def tent_lyapunov(mu: float = MU) -> float:
    """Exact: the slope magnitude is mu at every point, so λ = ln(mu) (for mu > 1)."""
    return float(np.log(mu))


def tent_bifurcation(mu_min: float = 1.0, mu_max: float = 2.0, n_mu: int = 1500, n_iter: int = 600, n_keep: int = 150):
    mu = np.linspace(mu_min, mu_max, n_mu)
    x = np.full_like(mu, 0.2)
    for _ in range(n_iter - n_keep):
        x = tent_step(x, mu)
    xs = []
    for _ in range(n_keep):
        x = tent_step(x, mu)
        xs.append(x.copy())
    return np.tile(mu, n_keep), np.concatenate(xs)

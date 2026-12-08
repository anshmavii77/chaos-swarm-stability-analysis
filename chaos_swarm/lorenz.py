"""Lorenz-63 flow  dx = σ(y-x), dy = x(ρ-z) - y, dz = xy - βz  (RK4), sampled at fixed intervals.

Unlike the maps, this is a continuous-time system: it is integrated with a small internal step and
sampled every ``sample_every`` steps, so one swarm step corresponds to ``dt * sample_every`` time units.
"""
from __future__ import annotations

import math

import numpy as np

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
DT, SAMPLE_EVERY = 0.02, 10          # internal step, samples per swarm step -> 0.2 time units


def lorenz_deriv(s: np.ndarray) -> np.ndarray:
    x, y, z = s[..., 0], s[..., 1], s[..., 2]
    return np.stack([SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z], axis=-1)


def lorenz_rk4(s: np.ndarray, h: float = DT) -> np.ndarray:
    k1 = lorenz_deriv(s)
    k2 = lorenz_deriv(s + 0.5 * h * k1)
    k3 = lorenz_deriv(s + 0.5 * h * k2)
    k4 = lorenz_deriv(s + h * k3)
    return s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def lorenz_ensemble(s0s, n_steps: int = 300, h: float = DT, sample_every: int = SAMPLE_EVERY,
                    transient: int = 0) -> np.ndarray:
    """Many trajectories at once -> shape (n_steps, k, 3), sampled every ``sample_every`` RK4 steps."""
    s = np.atleast_2d(np.array(s0s, dtype=float))
    for _ in range(transient):
        s = lorenz_rk4(s, h)
    out = np.empty((n_steps, s.shape[0], 3))
    for i in range(n_steps):
        out[i] = s
        for _ in range(sample_every):
            s = lorenz_rk4(s, h)
    return out


def lorenz_orbit(s0=(1.0, 1.0, 1.0), n_steps: int = 5000, h: float = DT, sample_every: int = SAMPLE_EVERY,
                 transient: int = 2000) -> np.ndarray:
    """Single trajectory -> shape (n_steps, 3)."""
    return lorenz_ensemble([s0], n_steps, h, sample_every, transient)[:, 0, :]


def lorenz_lyapunov(t_total: float = 400.0, h: float = DT, d0: float = 1e-8, renorm_every: int = 10) -> float:
    """Largest Lyapunov exponent per unit *time* (literature ≈ 0.906), Benettin method."""
    s = lorenz_orbit((1, 1, 1), 1, h, 1, transient=3000)[0]
    p = s + np.array([d0, 0.0, 0.0])
    total, n_blocks = 0.0, int(t_total / (h * renorm_every))
    for _ in range(n_blocks):
        for _ in range(renorm_every):
            s, p = lorenz_rk4(s, h), lorenz_rk4(p, h)
        d = np.linalg.norm(p - s)
        total += math.log(d / d0)
        p = s + d0 * (p - s) / d
    return total / (n_blocks * h * renorm_every)

"""Small numerical helpers shared across modules."""
from __future__ import annotations

import numpy as np


def standardize(x: np.ndarray, axis: int = 0) -> np.ndarray:
    """Zero-mean, unit-variance along ``axis`` (safe for constant signals)."""
    x = np.asarray(x, dtype=float)
    std = x.std(axis=axis, keepdims=True)
    return (x - x.mean(axis=axis, keepdims=True)) / np.maximum(std, 1e-12)


def detect_period(orbit: np.ndarray, tol: float = 1e-6, max_period: int = 64) -> int | None:
    """Smallest p with orbit[n+p] == orbit[n] (within tol) over the given orbit, else None.

    Pass an orbit that has already shed its transient. Works for 1D and (n, d) orbits.
    """
    orbit = np.asarray(orbit, dtype=float)
    for p in range(1, max_period + 1):
        if len(orbit) <= 2 * p:
            break
        diff = orbit[p:] - orbit[:-p]
        if np.max(np.abs(diff)) < tol:
            return p
    return None

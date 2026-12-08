"""Monte-Carlo ensembles and parameter sweeps over the swarm-vortex model."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .swarm_vortex import SwarmConfig, SwarmResult, run_swarm

METRICS = ("order", "dispersion", "ring_error", "occupancy", "centroid_drift")

# (source, coupling) series compared in the sweep
SWEEP_SERIES = (
    ("logistic", "independent"),
    ("henon", "independent"),
    ("tent", "independent"),
    ("ikeda", "independent"),
    ("lorenz", "independent"),
    ("noise", "independent"),
    ("henon", "common"),
)


def run_ensemble(cfg: SwarmConfig, n_runs: int = 10) -> list[SwarmResult]:
    """``n_runs`` replicas that differ only in seed (initial ring + driver orbits)."""
    return [run_swarm(replace(cfg, seed=cfg.seed + i)) for i in range(n_runs)]


def summarize_ensemble(results: list[SwarmResult], tail: int = 50) -> dict[str, tuple[float, float]]:
    """Mean and standard deviation across replicas of each tail-averaged metric."""
    table = [r.summary(tail) for r in results]
    return {m: (float(np.mean([t[m] for t in table])), float(np.std([t[m] for t in table]))) for m in METRICS}


def ensemble_timeseries(results: list[SwarmResult], name: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std across replicas of a per-step metric, shape (T,) or (T+1,)."""
    arr = np.stack([getattr(r, name) for r in results])
    return arr.mean(axis=0), arr.std(axis=0)


def strength_sweep(
    strengths: np.ndarray, n_runs: int = 8, base: SwarmConfig | None = None, tail: int = 50
) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Sweep ``chaos_strength`` for each series in ``SWEEP_SERIES``.

    Returns {(source, coupling): {metric: mean[len(strengths)], metric+"_std": ...}}.
    """
    base = base or SwarmConfig()
    out: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for source, coupling in SWEEP_SERIES:
        cols = {m: ([], []) for m in METRICS}
        for s in strengths:
            cfg = replace(base, chaos_source=source, coupling=coupling, chaos_strength=float(s))
            stats = summarize_ensemble(run_ensemble(cfg, n_runs), tail)
            for m in METRICS:
                cols[m][0].append(stats[m][0])
                cols[m][1].append(stats[m][1])
        out[(source, coupling)] = {
            **{m: np.array(v[0]) for m, v in cols.items()},
            **{m + "_std": np.array(v[1]) for m, v in cols.items()},
        }
    return out

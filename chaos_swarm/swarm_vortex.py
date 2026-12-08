"""2D swarm-vortex model driven by chaotic (or control) perturbations.

Each agent obeys, per time step ``dt``:
  * exact rotation about the core by ``omega * dt``  (organised swirl, no numerical outward spiral),
  * linear relaxation of its radius toward the ring radius ``R0`` with stiffness ``k_rad``,
  * an additive kick ``chaos_strength * amp_i * xi_t`` where ``xi_t`` is a unit-variance driver
    taken from the Logistic map, the Hénon map, white noise (control) or nothing.

Drivers are standardised (zero mean, unit variance) so every source injects the *same* energy;
any difference between them therefore comes from temporal/geometric structure, not amplitude.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .henon_map import henon_ensemble, henon_orbit
from .ikeda_map import ikeda_ensemble, ikeda_orbit
from .logistic_map import logistic_ensemble
from .lorenz import lorenz_ensemble, lorenz_orbit
from .tent_map import tent_ensemble
from .utils import standardize

CHAOS_SOURCES = ("none", "logistic", "henon", "tent", "ikeda", "lorenz", "noise")
CHAOTIC_SOURCES = ("logistic", "henon", "tent", "ikeda", "lorenz")
COUPLINGS = ("independent", "common")
AMP_LOW, AMP_HIGH = 0.6, 1.4  # per-agent kick amplitude range


@dataclass(frozen=True)
class SwarmConfig:
    n_agents: int = 60
    n_steps: int = 300
    chaos_source: str = "none"       # none | logistic | henon | tent | ikeda | lorenz | noise
    chaos_strength: float = 0.08     # kick scale (position units per step)
    coupling: str = "independent"    # independent: own orbit per agent | common: one shared orbit
    R0: float = 2.0                  # target ring radius
    omega: float = 0.18              # angular rate
    k_rad: float = 0.12              # radial cohesion stiffness
    dt: float = 0.25
    init_radius_std: float = 0.25
    ring_width: float = 0.5          # |r - R0| <= ring_width counts as "in formation"
    seed: int = 42

    def __post_init__(self):
        if self.chaos_source not in CHAOS_SOURCES:
            raise ValueError(f"chaos_source must be one of {CHAOS_SOURCES}, got {self.chaos_source!r}")
        if self.coupling not in COUPLINGS:
            raise ValueError(f"coupling must be one of {COUPLINGS}, got {self.coupling!r}")
        if self.n_agents < 1 or self.n_steps < 1:
            raise ValueError("n_agents and n_steps must be >= 1")
        if not 0.0 < self.k_rad * self.dt < 1.0:
            raise ValueError("need 0 < k_rad*dt < 1 for a stable radial update")

    @property
    def label(self) -> str:
        names = {"none": "Baseline", "logistic": "Logistic", "henon": "Hénon", "tent": "Tent", "ikeda": "Ikeda",
                 "lorenz": "Lorenz", "noise": "White noise"}
        s = names[self.chaos_source]
        if self.chaos_source != "none":
            s += f" ({self.chaos_strength:g}" + (", shared" if self.coupling == "common" else "") + ")"
        return s


@dataclass
class SwarmResult:
    config: SwarmConfig
    history: np.ndarray        # (n_steps+1, n_agents, 2) positions
    mean_radius: np.ndarray    # (n_steps+1,)
    dispersion: np.ndarray     # (n_steps+1,) std of radius about the core
    ring_error: np.ndarray     # (n_steps+1,) mean |r - R0|
    occupancy: np.ndarray      # (n_steps+1,) fraction of agents within ring_width of R0
    centroid_drift: np.ndarray # (n_steps+1,) |swarm centroid|
    order: np.ndarray          # (n_steps,)  mean cosine between step velocity and tangent
    angles0: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))  # initial polar angles

    @property
    def final_pos(self) -> np.ndarray:
        return self.history[-1]

    def summary(self, tail: int = 50) -> dict[str, float]:
        """Time-averaged metrics over the last ``tail`` steps (the quasi-stationary regime)."""
        return {
            "order": float(np.mean(self.order[-tail:])),
            "dispersion": float(np.mean(self.dispersion[-tail:])),
            "ring_error": float(np.mean(self.ring_error[-tail:])),
            "occupancy": float(np.mean(self.occupancy[-tail:])),
            "centroid_drift": float(np.mean(self.centroid_drift[-tail:])),
        }


@lru_cache(maxsize=128)
def _cached_driver(source: str, T: int, N: int, coupling: str, seed: int) -> np.ndarray:
    """Driver depends on everything except the strength, so sweeps can reuse it."""
    if source == "none":
        out = np.zeros((T, N, 2))
        out.setflags(write=False)
        return out
    rng = np.random.default_rng([seed, 7919])  # independent of the initial-condition stream
    k = N if coupling == "independent" else 1

    if source == "logistic":
        x = logistic_ensemble(rng.uniform(0.05, 0.95, k), r=3.9, n_steps=T, transient=200)
        y = logistic_ensemble(rng.uniform(0.05, 0.95, k), r=3.9, n_steps=T, transient=200)
    elif source == "tent":
        x = tent_ensemble(rng.uniform(0.05, 0.95, k), n_steps=T, transient=200)
        y = tent_ensemble(rng.uniform(0.05, 0.95, k), n_steps=T, transient=200)
    elif source == "henon":
        ref_x, ref_y = henon_orbit(0.1, 0.1, 1.4, 0.3, n_steps=5000, transient=500)  # points on the attractor
        idx = rng.integers(0, 5000, k)
        x, y = henon_ensemble(ref_x[idx], ref_y[idx], 1.4, 0.3, n_steps=T, transient=0)
    elif source == "ikeda":
        ref_x, ref_y = ikeda_orbit(0.1, 0.1, 0.9, n_steps=5000, transient=500)
        idx = rng.integers(0, 5000, k)
        x, y = ikeda_ensemble(ref_x[idx], ref_y[idx], 0.9, n_steps=T, transient=0)
    elif source == "lorenz":
        ref = lorenz_orbit((1.0, 1.0, 1.0), n_steps=2000, transient=2000)  # points on the attractor
        traj = lorenz_ensemble(ref[rng.integers(0, 2000, k)], n_steps=T)   # (T, k, 3)
        x, y = traj[:, :, 0], traj[:, :, 2]  # x and z: weakly correlated (x and y are nearly identical)
    else:  # noise
        x, y = rng.standard_normal((T, k)), rng.standard_normal((T, k))

    drv = np.stack([standardize(x), standardize(y)], axis=-1)  # (T, k, 2)
    out = np.repeat(drv, N, axis=1) if k == 1 else drv
    out.setflags(write=False)
    return out


def build_driver(cfg: SwarmConfig) -> np.ndarray:
    """Unit-variance driver of shape (n_steps, n_agents, 2) (read-only, cached)."""
    return _cached_driver(cfg.chaos_source, cfg.n_steps, cfg.n_agents, cfg.coupling, cfg.seed)


def white_noise_dispersion(cfg: SwarmConfig) -> float:
    """Analytic stationary radial std for i.i.d. unit-variance kicks (AR(1) radial dynamics).

    r_{t+1} - R0 = (1 - k dt)(r_t - R0) + s*amp*xi  =>  Var = s^2 E[amp^2] / (1 - (1 - k dt)^2).
    Tangential kicks only matter at second order (~ s^2 / 2R0) and are neglected.
    """
    lam = 1.0 - cfg.k_rad * cfg.dt
    amp2 = 1.0 + (AMP_HIGH - AMP_LOW) ** 2 / 12.0  # E[amp^2] for uniform amp
    return float(np.sqrt(cfg.chaos_strength**2 * amp2 / (1.0 - lam**2)))


def run_swarm(cfg: SwarmConfig) -> SwarmResult:
    rng = np.random.default_rng(cfg.seed)
    N, T = cfg.n_agents, cfg.n_steps
    angles0 = rng.uniform(0.0, 2.0 * np.pi, N)
    radii0 = cfg.R0 + rng.normal(0.0, cfg.init_radius_std, N)
    amp = rng.uniform(AMP_LOW, AMP_HIGH, (N, 1))
    pos = np.column_stack([radii0 * np.cos(angles0), radii0 * np.sin(angles0)])

    drv = build_driver(cfg)
    c, s = np.cos(cfg.omega * cfg.dt), np.sin(cfg.omega * cfg.dt)

    history = np.empty((T + 1, N, 2))
    order = np.empty(T)
    history[0] = pos
    for t in range(T):
        r = np.maximum(np.linalg.norm(pos, axis=1, keepdims=True), 1e-9)
        tangent = np.column_stack([-pos[:, 1], pos[:, 0]]) / r
        r_new = r - cfg.dt * cfg.k_rad * (r - cfg.R0)
        rotated = np.column_stack([c * pos[:, 0] - s * pos[:, 1], s * pos[:, 0] + c * pos[:, 1]]) * (r_new / r)
        new = rotated + cfg.chaos_strength * amp * drv[t]

        vel = (new - pos) / cfg.dt
        vel_hat = vel / (np.linalg.norm(vel, axis=1, keepdims=True) + 1e-12)
        order[t] = np.mean(np.sum(vel_hat * tangent, axis=1))
        pos = new
        history[t + 1] = pos

    radii = np.linalg.norm(history, axis=2)
    return SwarmResult(
        config=cfg,
        history=history,
        mean_radius=radii.mean(axis=1),
        dispersion=radii.std(axis=1),
        ring_error=np.abs(radii - cfg.R0).mean(axis=1),
        occupancy=(np.abs(radii - cfg.R0) <= cfg.ring_width).mean(axis=1),
        centroid_drift=np.linalg.norm(history.mean(axis=1), axis=1),
        order=order,
        angles0=angles0,
    )


@lru_cache(maxsize=64)
def _autocorr(source: str, seed: int, n_lags: int, n_samples: int, n_series: int) -> np.ndarray:
    z = _cached_driver(source, n_samples, n_series, "independent", seed).reshape(n_samples, -1)
    return np.array([np.mean(z[: n_samples - k] * z[k:]) for k in range(n_lags + 1)])


def driver_autocorrelation(cfg: SwarmConfig, n_lags: int = 80, n_samples: int = 8_000, n_series: int = 16) -> np.ndarray:
    """Mean autocorrelation rho(0..n_lags) of the unit-variance driver (averaged over series and x/y)."""
    return _autocorr(cfg.chaos_source, cfg.seed, n_lags, n_samples, n_series)


def predict_dispersion(cfg: SwarmConfig, n_lags: int = 80) -> float:
    """Linear-response prediction of the stationary radial std for *any* driver.

    Var(r) = s^2 E[amp^2] / (1 - lam^2) * [1 + 2 sum_k lam^k rho(k)],  lam = 1 - k_rad dt.
    With rho(k) = 0 for k >= 1 this reduces to ``white_noise_dispersion``.
    """
    if cfg.chaos_source == "none" or cfg.chaos_strength == 0.0:
        return 0.0
    lam = 1.0 - cfg.k_rad * cfg.dt
    rho = driver_autocorrelation(cfg, n_lags)
    amp2 = 1.0 + (AMP_HIGH - AMP_LOW) ** 2 / 12.0
    gain = 1.0 + 2.0 * np.sum(lam ** np.arange(1, n_lags + 1) * rho[1:])
    var = cfg.chaos_strength**2 * amp2 / (1.0 - lam**2) * max(gain, 0.0)
    return float(np.sqrt(var))

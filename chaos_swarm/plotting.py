"""All figures. Pure presentation: no numerics live here beyond light post-processing."""
from __future__ import annotations

import os
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from .experiments import (SWEEP_SERIES, ensemble_timeseries, run_ensemble, strength_sweep,
                          summarize_ensemble)
from .henon_map import (henon_bifurcation, henon_lyapunov, henon_orbit, henon_sensitivity,
                        kaplan_yorke_dimension)
from .ikeda_map import ikeda_lyapunov, ikeda_orbit
from .logistic_map import (R_ACCUMULATION, logistic_bifurcation, logistic_lyapunov, logistic_orbit,
                           logistic_sensitivity)
from .lorenz import DT as LORENZ_DT, SAMPLE_EVERY as LORENZ_EVERY, lorenz_lyapunov, lorenz_orbit
from .tent_map import tent_bifurcation, tent_lyapunov, tent_orbit
from .swarm_vortex import (SwarmConfig, build_driver, driver_autocorrelation, predict_dispersion,
                           white_noise_dispersion)
from .utils import detect_period

COLORS = {
    "none": "#4c78a8", "logistic": "#f58518", "henon": "#e45756", "tent": "#54a24b",
    "ikeda": "#b279a2", "lorenz": "#9d755d", "noise": "#7f7f7f", "henon-common": "#72b7b2",
}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.labelsize": 9.5, "legend.frameon": False, "legend.fontsize": 8.5,
        "font.size": 9.5, "savefig.bbox": "tight",
    })


def _save(fig, output_dir: str, name: str, dpi: int = 170) -> str:
    path = os.path.join(output_dir, name)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def series_color(source: str, coupling: str = "independent") -> str:
    return COLORS["henon-common"] if (source == "henon" and coupling == "common") else COLORS[source]


# --------------------------------------------------------------------------- logistic
def plot_logistic(output_dir: str) -> dict:
    apply_style()
    files, metrics = [], {"lyapunov": {}, "period": {}}

    r_values = [2.8, 3.2, 3.55, 3.9]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True, sharey=True)
    for ax, r in zip(axes.flat, r_values):
        lam = logistic_lyapunov(r)
        period = detect_period(logistic_orbit(0.2, r, 400, 4000))
        state = f"period-{period}" if period else "chaotic"
        metrics["lyapunov"][f"r={r}"] = lam
        metrics["period"][f"r={r}"] = period
        ax.plot(logistic_orbit(0.2, r, 100), "-o", ms=2.8, lw=0.9, color="#4c78a8" if lam < 0 else "#e45756")
        ax.set_title(f"r = {r}  ·  {state}  ·  λ = {lam:+.3f}")
        ax.set_ylim(0, 1)
    for ax in axes[1]:
        ax.set_xlabel("iteration n")
    for ax in axes[:, 0]:
        ax.set_ylabel("$x_n$")
    fig.suptitle("Logistic map: from fixed point to chaos", fontsize=13, fontweight="bold")
    files.append(_save(fig, output_dir, "logistic_trajectories.png"))

    # bifurcation + Lyapunov, stacked on a shared r axis
    R, X = logistic_bifurcation(n_r=2400)
    r_grid = np.linspace(2.5, 4.0, 2400)
    lam = logistic_lyapunov(r_grid, n_steps=1500, transient=500)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    a1.plot(R, X, ",", color="k", alpha=0.3)
    a1.axvline(R_ACCUMULATION, color="#e45756", ls="--", lw=1)
    a1.text(R_ACCUMULATION + 0.01, 0.04, "onset of chaos\nr ≈ 3.5699", color="#e45756", fontsize=8.5)
    a1.annotate("period-3 window", xy=(3.8284, 0.5), xytext=(3.62, 0.08), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color="0.3"))
    a1.set_ylabel("asymptotic $x_n$")
    a1.set_title("Logistic bifurcation diagram and Lyapunov exponent")
    a2.fill_between(r_grid, lam, 0, where=lam >= 0, color="#e45756", alpha=0.75, lw=0, label="λ > 0 (chaos)")
    a2.fill_between(r_grid, lam, 0, where=lam < 0, color="#4c78a8", alpha=0.75, lw=0, label="λ < 0 (order)")
    a2.axhline(0, color="k", lw=0.8)
    a2.set_ylim(-2, 0.8)
    a2.set_xlabel("control parameter r")
    a2.set_ylabel("λ")
    a2.legend(loc="lower left", ncol=2)
    files.append(_save(fig, output_dir, "logistic_bifurcation.png"))

    # cobweb + sensitivity
    r, x0 = 3.9, 0.2
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    xs = np.linspace(0, 1, 400)
    a1.plot(xs, r * xs * (1 - xs), color="k", lw=1.3, label="f(x)")
    a1.plot(xs, xs, color="0.5", lw=1, label="y = x")
    x, pts = x0, [(x0, 0.0)]
    for _ in range(45):
        y = r * x * (1 - x)
        pts += [(x, y), (y, y)]
        x = y
    pts = np.array(pts)
    a1.plot(pts[:, 0], pts[:, 1], color="#e45756", lw=0.7, alpha=0.8)
    a1.set(title="Cobweb diagram, r = 3.9", xlabel="$x_n$", ylabel="$x_{n+1}$", xlim=(0, 1), ylim=(0, 1))
    a1.legend(loc="upper left")
    ea, eb, dist = logistic_sensitivity(r, x0, 1e-9, 70)
    a2.semilogy(np.maximum(dist, 1e-18), color="#e45756", lw=1.4, label="|Δx|, initial gap 1e-9")
    lam = logistic_lyapunov(r)
    n = np.arange(70)
    a2.semilogy(n, 1e-9 * np.exp(lam * n), "k--", lw=1, label=f"exp(λn), λ = {lam:.3f}")
    a2.set(title="Sensitivity to initial conditions", xlabel="iteration n", ylabel="separation", ylim=(1e-11, 2))
    a2.legend(loc="lower right")
    files.append(_save(fig, output_dir, "logistic_cobweb_sensitivity.png"))
    metrics["files"] = files
    return metrics


# --------------------------------------------------------------------------- henon
def plot_henon(output_dir: str) -> dict:
    apply_style()
    files = []
    l1, l2 = henon_lyapunov()
    d_ky = kaplan_yorke_dimension(l1, l2)

    xp, yp = henon_orbit(0.1, 0.1, 1.05, 0.3, n_steps=400, transient=4000)
    period = detect_period(np.column_stack([xp, yp]))
    xc, yc = henon_orbit(0.1, 0.1, 1.4, 0.3, n_steps=250_000, transient=500)
    zoom = (0.55, 0.85, 0.15, 0.21)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9))
    axes[0].scatter(xp, yp, s=28, color="#4c78a8")
    axes[0].set_title(f"a = 1.05: periodic (period-{period})")
    axes[1].plot(xc, yc, ",", color="#e45756", alpha=0.5)
    axes[1].add_patch(plt.Rectangle((zoom[0], zoom[2]), zoom[1] - zoom[0], zoom[3] - zoom[2],
                                    fill=False, ec="k", lw=1))
    axes[1].set_title(f"a = 1.4: strange attractor (λ₁ = {l1:.3f}, D_KY = {d_ky:.3f})")
    sel = (xc > zoom[0]) & (xc < zoom[1]) & (yc > zoom[2]) & (yc < zoom[3])
    axes[2].plot(xc[sel], yc[sel], ".", ms=0.7, color="#e45756", alpha=0.6)
    axes[2].set_title("Zoom: self-similar fine structure")
    for ax in axes:
        ax.set_xlabel("$x_n$")
        ax.set_ylabel("$y_n$")
    fig.suptitle("Hénon map phase space (b = 0.3)", fontsize=13, fontweight="bold")
    files.append(_save(fig, output_dir, "henon_phase_space.png"))

    sens = henon_sensitivity(1e-6)
    n = np.arange(len(sens["distance"]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.plot(sens["x1"], lw=1.4, label="$x_0$ = 0.100000")
    a1.plot(sens["x2"], "--", lw=1.4, label="$x_0$ = 0.100001")
    a1.set(title="Two orbits, Δx₀ = 10⁻⁶", xlabel="iteration n", ylabel="$x_n$")
    a1.legend()
    a2.semilogy(n, sens["distance"], color="#e45756", lw=1.4, label="separation")
    a2.semilogy(n, 1e-6 * np.exp(l1 * n), "k--", lw=1, label=f"exp(λ₁n), λ₁ = {l1:.3f}")
    a2.axhline(0.1, color="0.5", lw=0.8, ls=":")
    a2.set(title=f"Exponential divergence (measured λ ≈ {sens['lyapunov_estimate']:.2f})",
           xlabel="iteration n", ylabel="Euclidean separation", ylim=(5e-7, 5))
    a2.legend(loc="lower right")
    files.append(_save(fig, output_dir, "henon_sensitivity.png"))

    A, X = henon_bifurcation()
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(A, X, ",", color="k", alpha=0.25)
    for a_val, col in ((1.05, "#4c78a8"), (1.4, "#e45756")):
        ax.axvline(a_val, color=col, ls="--", lw=1)
    ax.set(title="Hénon bifurcation diagram (b = 0.3)", xlabel="a", ylabel="asymptotic $x_n$")
    files.append(_save(fig, output_dir, "henon_bifurcation.png"))

    return {
        "lyapunov_1": l1, "lyapunov_2": l2, "kaplan_yorke_dimension": d_ky,
        "max_initial_divergence": float(np.max(sens["distance"])),
        "divergence_step_0.1": sens["divergence_step"],
        "measured_lyapunov_from_divergence": sens["lyapunov_estimate"],
        "period_at_a_1.05": period,
        "x_range": (float(xc.min()), float(xc.max())), "y_range": (float(yc.min()), float(yc.max())),
        "files": files,
    }


# --------------------------------------------------------------------------- swarm
def swarm_cases(strength: float = 0.07, high: float = 0.35, seed: int = 42) -> list[SwarmConfig]:
    base = SwarmConfig(seed=seed, chaos_strength=strength)
    return [
        replace(base, chaos_source="none", chaos_strength=0.0),
        replace(base, chaos_source="logistic"),
        replace(base, chaos_source="henon"),
        replace(base, chaos_source="tent"),
        replace(base, chaos_source="ikeda"),
        replace(base, chaos_source="lorenz"),
        replace(base, chaos_source="noise"),
        replace(base, chaos_source="henon", chaos_strength=high),
        replace(base, chaos_source="henon", coupling="common"),
    ]


def _trail_collection(ax, hist: np.ndarray, colors: np.ndarray, tail: int = 35, lw: float = 1.0):
    segs = [hist[-tail:, i, :] for i in range(hist.shape[1])]
    ax.add_collection(LineCollection(segs, colors=colors, linewidths=lw, alpha=0.45))


def plot_swarm(output_dir: str, n_runs: int = 12) -> dict:
    apply_style()
    cases = swarm_cases()
    ensembles = [run_ensemble(c, n_runs) for c in cases]
    files, metrics = [], {}
    titles = ["1. Baseline vortex", "2. Logistic-driven", "3. Hénon-driven", "4. Tent-driven",
              "5. Ikeda-driven", "6. Lorenz-driven", "7. White-noise control", "8. Hénon, high strength",
              "9. Hénon, shared drive"]

    fig, axes = plt.subplots(3, 3, figsize=(13.5, 14))
    for ax, cfg, ens, title in zip(axes.flat, cases, ensembles, titles):
        res = ens[0]
        colors = plt.cm.hsv(res.angles0 / (2 * np.pi))
        _trail_collection(ax, res.history, colors)
        ax.scatter(res.final_pos[:, 0], res.final_pos[:, 1], s=26, c=colors, edgecolors="k", linewidths=0.4, zorder=3)
        ax.scatter([0], [0], color="k", marker="x", s=55, zorder=4)
        ax.add_patch(plt.Circle((0, 0), cfg.R0, fill=False, ls=":", ec="0.4", lw=0.9))
        st = summarize_ensemble(ens)
        ax.set_title(f"{title}\nσ_r = {st['dispersion'][0]:.3f} ± {st['dispersion'][1]:.3f}   "
                     f"order = {st['order'][0]:.2f}   in-ring = {st['occupancy'][0]:.0%}", fontsize=9.3)
        ax.set(xlim=(-5, 5), ylim=(-5, 5), aspect="equal")
        metrics[cfg.label] = {k: {"mean": v[0], "std": v[1]} for k, v in st.items()}
    fig.suptitle(f"Swarm-vortex snapshots at step {cases[0].n_steps} (colour = initial angle, dotted = target ring; "
                 f"stats over {n_runs} runs)", fontsize=12, fontweight="bold")
    files.append(_save(fig, output_dir, "swarm_vortex_comparison.png"))

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    panels = [("dispersion", "Radial dispersion σ_r (lower = more cohesive)"),
              ("order", "Rotational order (1 = ideal vortex)"),
              ("occupancy", "Fraction of agents within ring ± 0.5"),
              ("centroid_drift", "Centroid drift |⟨x⟩|")]
    for ax, (name, title) in zip(axes.flat, panels):
        for cfg, ens in zip(cases, ensembles):
            m, s = ensemble_timeseries(ens, name)
            t = np.arange(len(m))
            col = series_color(cfg.chaos_source, cfg.coupling)
            ls = "--" if cfg.chaos_strength > 0.2 else "-"
            ax.plot(t, m, color=col, ls=ls, lw=1.4, label=cfg.label)
            ax.fill_between(t, m - s, m + s, color=col, alpha=0.15, lw=0)
        ax.set(title=title, xlabel="step")
    axes[0, 0].legend(ncol=2, fontsize=7.5)
    fig.suptitle(f"Swarm stability metrics (mean ± std over {n_runs} runs)", fontsize=13, fontweight="bold")
    files.append(_save(fig, output_dir, "swarm_stability_metrics.png"))
    metrics["files"] = files
    return metrics


def plot_driver_analysis(output_dir: str, n_lags: int = 40) -> dict:
    """Why equal-variance drivers disturb the swarm differently: autocorrelation and spectrum."""
    apply_style()
    sources = ("logistic", "henon", "tent", "ikeda", "lorenz", "noise")
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 4.8))
    stats = {}
    for src in sources:
        cfg = SwarmConfig(chaos_source=src, chaos_strength=0.07)
        rho = driver_autocorrelation(cfg, n_lags)
        a1.plot(np.arange(n_lags + 1), rho, "o-", ms=3, lw=1, color=COLORS[src], label=src)
        drv = build_driver(replace(cfg, n_steps=4096, n_agents=16))[:, :, 0]
        seg = drv.T.reshape(16 * 16, 256)  # 256 Welch segments of length 256
        psd = (np.abs(np.fft.rfft(seg * np.hanning(256), axis=1)) ** 2).mean(axis=0)
        psd /= psd.mean()
        f = np.fft.rfftfreq(256)
        a2.semilogy(f, psd + 1e-6, color=COLORS[src], lw=1.3, label=src)
        stats[src] = {"lag1_autocorr": float(rho[1]), "low_freq_power": float(psd[1:6].mean())}
    a1.axhline(0, color="k", lw=0.7)
    a1.set(title="Driver autocorrelation ρ(k)", xlabel="lag k", ylabel="ρ")
    a1.legend()
    a2.set(title="Driver power spectrum (normalised)", xlabel="frequency (cycles/step)", ylabel="relative power")
    a2.legend()
    strengths = np.linspace(0.02, 0.3, 8)
    for src in sources:
        pred = [predict_dispersion(SwarmConfig(chaos_source=src, chaos_strength=s)) for s in strengths]
        meas = [summarize_ensemble(run_ensemble(SwarmConfig(chaos_source=src, chaos_strength=s), 6))["dispersion"][0]
                for s in strengths]
        a3.plot(pred, meas, "o", color=COLORS[src], label=src)
    lim = a3.get_xlim()[1]
    a3.plot([0, lim], [0, lim], "k--", lw=0.9, label="prediction = simulation")
    a3.set(title="Autocorrelation prediction vs simulation", xlabel="predicted σ_r", ylabel="simulated σ_r")
    a3.legend()
    fig.suptitle("Same variance, different dynamics: the driver's autocorrelation sets how hard it hits the vortex",
                 fontsize=12.5, fontweight="bold")
    stats["files"] = [_save(fig, output_dir, "driver_analysis.png")]
    return stats


def plot_sweep(output_dir: str, n_runs: int = 8, n_strengths: int = 13) -> dict:
    apply_style()
    strengths = np.linspace(0.0, 0.4, n_strengths)
    sweep = strength_sweep(strengths, n_runs=n_runs)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    spec = [("dispersion", "Radial dispersion σ_r"), ("order", "Rotational order"), ("occupancy", "In-ring fraction")]
    labels = {("logistic", "independent"): "Logistic", ("henon", "independent"): "Hénon",
              ("tent", "independent"): "Tent", ("ikeda", "independent"): "Ikeda", ("lorenz", "independent"): "Lorenz",
              ("noise", "independent"): "White noise (control)", ("henon", "common"): "Hénon, shared drive"}
    for ax, (m, title) in zip(axes, spec):
        for key in SWEEP_SERIES:
            d = sweep[key]
            col = series_color(*key)
            ax.plot(strengths, d[m], "-o", ms=3, lw=1.4, color=col, label=labels[key])
            ax.fill_between(strengths, d[m] - d[m + "_std"], d[m] + d[m + "_std"], color=col, alpha=0.15, lw=0)
        ax.set(title=title, xlabel="chaos strength")
    theory = [white_noise_dispersion(SwarmConfig(chaos_strength=s)) for s in strengths]
    axes[0].plot(strengths, theory, "k--", lw=1, label="white-noise theory")
    axes[0].legend(fontsize=7.5)
    fig.suptitle("How much perturbation can the vortex take? Strength sweep", fontsize=13, fontweight="bold")
    path = _save(fig, output_dir, "swarm_strength_sweep.png")
    return {"files": [path], "strengths": strengths.tolist(),
            "dispersion": {labels[k]: sweep[k]["dispersion"].tolist() for k in SWEEP_SERIES}}


# --------------------------------------------------------------------------- gallery of all maps
def plot_maps_gallery(output_dir: str) -> dict:
    """One overview figure of every chaotic system plus a Lyapunov comparison."""
    apply_style()
    lam = {"Logistic (r=3.9)": logistic_lyapunov(3.9), "Hénon (1.4, 0.3)": henon_lyapunov()[0],
           "Tent (mu=1.99)": tent_lyapunov(), "Ikeda (u=0.9)": ikeda_lyapunov()}
    lam_lorenz_time = lorenz_lyapunov()
    lam["Lorenz (per sample)"] = lam_lorenz_time * LORENZ_DT * LORENZ_EVERY

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    ax = axes[0, 0]                                  # logistic return map
    x = logistic_orbit(0.2, 3.9, 4000, 200)
    ax.plot(x[:-1], x[1:], ".", ms=2, color=COLORS["logistic"], alpha=0.6)
    ax.set(title="Logistic: return map $x_{n+1}$ vs $x_n$", xlabel="$x_n$", ylabel="$x_{n+1}$")

    ax = axes[0, 1]                                  # henon
    hx, hy = henon_orbit(n_steps=60_000)
    ax.plot(hx, hy, ",", color=COLORS["henon"], alpha=0.5)
    ax.set(title="Hénon: strange attractor", xlabel="x", ylabel="y")

    ax = axes[0, 2]                                  # tent
    x = tent_orbit(0.2, 1.99, 4000, 200)
    ax.plot(x[:-1], x[1:], ".", ms=2, color=COLORS["tent"], alpha=0.6)
    ax.set(title="Tent: return map (mu = 1.99)", xlabel="$x_n$", ylabel="$x_{n+1}$")

    ax = axes[1, 0]                                  # ikeda
    ix, iy = ikeda_orbit(n_steps=80_000)
    ax.plot(ix, iy, ",", color=COLORS["ikeda"], alpha=0.5)
    ax.set(title="Ikeda: strange attractor (u = 0.9)", xlabel="x", ylabel="y")

    ax = axes[1, 1]                                  # lorenz
    orb = lorenz_orbit(n_steps=12_000, sample_every=1)
    ax.plot(orb[:, 0], orb[:, 2], lw=0.25, color=COLORS["lorenz"], alpha=0.7)
    ax.set(title="Lorenz-63: butterfly (x–z projection)", xlabel="x", ylabel="z")

    ax = axes[1, 2]                                  # lyapunov comparison
    names, vals = list(lam), list(lam.values())
    cols = [COLORS[k] for k in ("logistic", "henon", "tent", "ikeda", "lorenz")]
    ax.barh(names, vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set(title="Largest Lyapunov exponent (>0 = chaos)", xlabel="λ (per iteration / sample)", xlim=(0, 0.85))
    ax.invert_yaxis()
    fig.suptitle("The chaotic systems used as swarm drivers", fontsize=13.5, fontweight="bold")
    path = _save(fig, output_dir, "chaos_maps_gallery.png")
    return {"files": [path], "lyapunov": lam, "lorenz_lyapunov_per_time": lam_lorenz_time}

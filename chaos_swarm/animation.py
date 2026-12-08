"""Live / exportable animation of the swarm-vortex under different drivers."""
from __future__ import annotations

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection

from .plotting import COLORS, apply_style, series_color
from .swarm_vortex import SwarmConfig, run_swarm

DEFAULT_CASES = (
    ("Baseline vortex (ordered)", dict(chaos_source="none", chaos_strength=0.0)),
    ("Logistic map chaos (1D)", dict(chaos_source="logistic", chaos_strength=0.08)),
    ("Hénon map chaos (2D strange attractor)", dict(chaos_source="henon", chaos_strength=0.08)),
    ("Ikeda map chaos (2D)", dict(chaos_source="ikeda", chaos_strength=0.08)),
    ("Lorenz flow chaos (3D)", dict(chaos_source="lorenz", chaos_strength=0.08)),
    ("White-noise control", dict(chaos_source="noise", chaos_strength=0.08)),
)


def build_animation(n_agents: int = 60, n_steps: int = 300, trail: int = 15, seed: int = 42,
                    interval: int = 30, stride: int = 1):
    """Return (fig, FuncAnimation). ``stride`` > 1 skips frames (shorter GIFs)."""
    apply_style()
    base = SwarmConfig(n_agents=n_agents, n_steps=n_steps, seed=seed)
    results = [run_swarm(replace(base, **kw)) for _, kw in DEFAULT_CASES]
    n_cases = len(results)

    ncols = 3
    nrows = (n_cases + ncols - 1) // ncols
    fig = plt.figure(figsize=(12.5, 4.1 * nrows + 2.6))
    gs = fig.add_gridspec(nrows + 1, ncols, height_ratios=[3] * nrows + [1.3])
    axes = [fig.add_subplot(gs[i // ncols, i % ncols]) for i in range(n_cases)]
    ax_m = fig.add_subplot(gs[nrows, :])

    scats, trails = [], []
    for ax, (title, _), res in zip(axes, DEFAULT_CASES, results):
        colors = plt.cm.hsv(res.angles0 / (2 * np.pi))
        ax.set(xlim=(-4.5, 4.5), ylim=(-4.5, 4.5), aspect="equal")
        ax.set_title(title, fontsize=10)
        ax.add_patch(plt.Circle((0, 0), base.R0, fill=False, ls=":", ec="0.45", lw=0.9))
        ax.scatter([0], [0], color="k", marker="x", s=60, zorder=5)
        lc = LineCollection([], colors=colors, linewidths=1.0, alpha=0.4)
        ax.add_collection(lc)
        trails.append(lc)
        scats.append(ax.scatter(res.history[0, :, 0], res.history[0, :, 1], s=32, c=colors,
                                edgecolors="k", linewidths=0.4, zorder=4))

    lines = []
    for (title, kw), res in zip(DEFAULT_CASES, results):
        (ln,) = ax_m.plot([], [], lw=1.5, color=series_color(kw["chaos_source"]), label=title.split(" (")[0].replace(" chaos", ""))
        lines.append(ln)
    ax_m.set(xlim=(0, n_steps), ylim=(0, max(0.2, 1.1 * max(r.dispersion.max() for r in results))),
             xlabel="step", ylabel="radial dispersion σ_r")
    ax_m.legend(ncol=n_cases, loc="upper left", fontsize=8)
    title_txt = fig.suptitle("", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    frames = list(range(0, n_steps + 1, stride))

    def update(frame: int):
        title_txt.set_text(f"Swarm-vortex live simulation: step {frame}/{n_steps}")
        start = max(0, frame - trail)
        for sc, lc, ln, res in zip(scats, trails, lines, results):
            sc.set_offsets(res.history[frame])
            lc.set_segments([res.history[start:frame + 1, i, :] for i in range(n_agents)])
            ln.set_data(np.arange(frame + 1), res.dispersion[:frame + 1])
        return [*scats, *trails, *lines, title_txt]

    ani = FuncAnimation(fig, update, frames=frames, interval=interval, blit=False)
    return fig, ani


def animate_swarm(save: str | None = None, show: bool = True, fps: int = 30, stride: int = 1, **kwargs) -> None:
    fig, ani = build_animation(stride=stride, **kwargs)
    if save:
        if save.lower().endswith(".gif"):
            from matplotlib.animation import PillowWriter
            ani.save(save, writer=PillowWriter(fps=fps), dpi=80)
        else:
            ani.save(save, fps=fps, dpi=100)  # needs ffmpeg for .mp4
        print(f"saved animation -> {save}")
    if show:
        plt.show()
    else:
        plt.close(fig)

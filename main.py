"""Run the full chaos -> swarm-vortex analysis.

    python main.py                 # everything, ~1 minute
    python main.py --quick         # fewer Monte-Carlo runs, for a fast check
    python main.py --gif out.gif   # also export the animation
"""
from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")  # headless-safe; live_vortex.py handles interactive display

from chaos_swarm.plotting import (plot_driver_analysis, plot_henon, plot_logistic, plot_maps_gallery,
                                  plot_swarm, plot_sweep)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if hasattr(o, "item"):
        return o.item()
    return o


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default="outputs", help="output directory (default: outputs)")
    ap.add_argument("--runs", type=int, default=12, help="Monte-Carlo replicas per swarm case")
    ap.add_argument("--sweep-runs", type=int, default=8, help="replicas per point in the strength sweep")
    ap.add_argument("--quick", action="store_true", help="fast mode: few replicas, coarse sweep")
    ap.add_argument("--no-sweep", action="store_true", help="skip the strength sweep")
    ap.add_argument("--gif", metavar="PATH", help="also export the live animation as a GIF/MP4")
    args = ap.parse_args()
    if args.quick:
        args.runs, args.sweep_runs = 4, 3

    os.makedirs(args.output, exist_ok=True)
    t0 = time.time()
    step = lambda msg: print(f"[{time.time() - t0:5.1f}s] {msg}")

    step("Logistic map analysis...")
    log = plot_logistic(args.output)
    step("Hénon map analysis...")
    hen = plot_henon(args.output)
    step("Gallery of all chaotic systems (Tent, Ikeda, Lorenz)...")
    gal = plot_maps_gallery(args.output)
    step(f"Swarm-vortex ensembles ({args.runs} runs per case)...")
    swarm = plot_swarm(args.output, n_runs=args.runs)
    step("Driver autocorrelation / spectrum analysis...")
    drv = plot_driver_analysis(args.output)
    sweep = None
    if not args.no_sweep:
        step("Strength sweep...")
        sweep = plot_sweep(args.output, n_runs=args.sweep_runs, n_strengths=7 if args.quick else 13)
    if args.gif:
        from chaos_swarm.animation import animate_swarm
        step("Rendering animation...")
        animate_swarm(save=args.gif, show=False, stride=3 if args.gif.endswith(".gif") else 1)

    print("\n" + "=" * 72)
    print("COMPARATIVE ANALYSIS SUMMARY (all numbers computed by this run)")
    print("=" * 72)
    print("\n[1] Logistic map: Lyapunov exponent and attractor period (λ > 0 => chaos)")
    for k, lam in log["lyapunov"].items():
        p = log["period"][k]
        print(f"   {k:<8} λ = {lam:+.4f}   {'period-' + str(p) if p else 'aperiodic (chaotic)'}")

    print("\n[2] Hénon map (a=1.4, b=0.3)")
    print(f"   λ1 = {hen['lyapunov_1']:+.4f}, λ2 = {hen['lyapunov_2']:+.4f}  (λ1+λ2 = ln b = -1.2040)")
    print(f"   Kaplan-Yorke dimension = {hen['kaplan_yorke_dimension']:.4f}  (literature: ~1.26)")
    print(f"   Δx0 = 1e-6 grows past 0.1 at step {hen['divergence_step_0.1']}; "
          f"measured λ ≈ {hen['measured_lyapunov_from_divergence']:.3f}")
    print(f"   a=1.05 is periodic: period-{hen['period_at_a_1.05']}")
    print(f"   attractor bounds  x: ({hen['x_range'][0]:.3f}, {hen['x_range'][1]:.3f})  "
          f"y: ({hen['y_range'][0]:.3f}, {hen['y_range'][1]:.3f})")

    print("\n[2b] Additional chaotic systems: largest Lyapunov exponent")
    for k, v in gal["lyapunov"].items():
        print(f"   {k:<22} λ = {v:+.4f}")
    print(f"   (Lorenz per unit time = {gal['lorenz_lyapunov_per_time']:.3f}; literature ≈ 0.906)")

    print(f"\n[3] Swarm-vortex, tail-averaged, mean ± std over {args.runs} runs")
    print(f"   {'Condition':<24}| {'Order':<14}| {'Dispersion σ_r':<16}| {'In-ring':<14}| Centroid drift")
    print("   " + "-" * 82)
    for name, st in {k: v for k, v in swarm.items() if k != "files"}.items():
        f = lambda m, d=3: f"{st[m]['mean']:.{d}f}±{st[m]['std']:.{d}f}"
        print(f"   {name:<24}| {f('order'):<14}| {f('dispersion'):<16}| {f('occupancy', 2):<14}| {f('centroid_drift')}")

    print("\n[4] Driver structure (unit variance in all cases)")
    for src in ("logistic", "henon", "tent", "ikeda", "lorenz", "noise"):
        print(f"   {src:<9} lag-1 autocorrelation = {drv[src]['lag1_autocorr']:+.3f}   "
              f"low-frequency power = {drv[src]['low_freq_power']:.2f}x white")

    files = [*log["files"], *hen["files"], *gal["files"], *swarm["files"], *drv["files"], *(sweep["files"] if sweep else [])]
    with open(os.path.join(args.output, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(_jsonable({"logistic": log, "henon": hen, "other_maps": gal, "swarm": swarm, "drivers": drv,
                             "sweep": sweep}), fh, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(files)} figures + metrics.json to ./{args.output}/  ({time.time() - t0:.1f}s)")
    for f in files:
        print("   ->", f)


if __name__ == "__main__":
    main()

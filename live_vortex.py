"""Interactive live animation of the swarm vortex.

    python live_vortex.py                      # open a window
    python live_vortex.py --save vortex.gif    # export without a window (headless-safe)
"""
import argparse

from chaos_swarm.animation import animate_swarm

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", metavar="PATH", help="write .gif (Pillow) or .mp4 (needs ffmpeg)")
    ap.add_argument("--no-show", action="store_true", help="do not open a window")
    ap.add_argument("--agents", type=int, default=60)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stride", type=int, default=1, help="frame stride (use 3 for a lighter GIF)")
    a = ap.parse_args()
    if a.save and a.no_show:
        import matplotlib
        matplotlib.use("Agg")
    animate_swarm(save=a.save, show=not a.no_show, n_agents=a.agents, n_steps=a.steps, seed=a.seed, stride=a.stride)

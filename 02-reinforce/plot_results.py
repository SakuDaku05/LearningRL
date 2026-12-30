"""Compare baselines: batch return vs env steps (mean over seeds, band = min..max) and gradient norm.
Usage: python plot_results.py [results/CartPole-v1]"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"none": "#c0334d", "mean": "#b7791f", "value": "#0e7c86"}


def on_grid(run, col, grid):
    u = np.array(run["updates"], float)
    return np.interp(grid, u[:, 0], u[:, col])      # col 1 = batch return, 2 = grad norm


def smooth(y, k=5):
    if len(y) < k:
        return y
    return np.convolve(np.pad(y, (k - 1, 0), mode="edge"), np.ones(k) / k, mode="valid")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("results/*"))[0]
    variants = [d for d in ("none", "mean", "value") if os.path.isdir(os.path.join(root, d))]
    data = {v: [json.load(open(f)) for f in sorted(glob.glob(os.path.join(root, v, "seed*.json")))] for v in variants}
    budget = min(r["config"]["env_steps"] for v in variants for r in data[v])
    grid = np.linspace(2000, budget * 0.98, 150)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for v in variants:
        for ai, (col, title) in enumerate([(1, "Batch return (sampled policy, smoothed)"), (2, "Policy-gradient norm per update")]):
            Y = np.array([smooth(on_grid(r, col, grid)) for r in data[v]])
            ax[ai].plot(grid, Y.mean(0), color=COLORS[v], lw=2.2, label=f"{v} ({len(Y)} seeds)")
            ax[ai].fill_between(grid, Y.min(0), Y.max(0), color=COLORS[v], alpha=0.18)
            ax[ai].set(title=title, xlabel="env steps")
    ax[1].set_yscale("log")
    ax[0].legend()
    fig.suptitle("REINFORCE on " + os.path.basename(root))
    fig.tight_layout()
    png = root.rstrip("/\\") + "_curves.png"
    fig.savefig(png, dpi=130)
    print(png)
    # second figure: every seed drawn separately, one panel per baseline (the band above hides single runs)
    fig2, axs = plt.subplots(1, len(variants), figsize=(13, 3.8), sharey=True)
    for a, v in zip(np.atleast_1d(axs), variants):
        for r in data[v]:
            u = np.array(r["updates"], float)
            a.plot(u[:, 0], smooth(u[:, 1], 3), lw=1.4, label=f"seed {r['seed']}")
        a.axhline(500, color="grey", lw=0.8, ls="--")
        a.set(title=f"baseline: {v}", xlabel="env steps")
    np.atleast_1d(axs)[0].set_ylabel("batch return (sampled policy)")
    np.atleast_1d(axs)[0].legend(loc="lower right")
    fig2.suptitle("REINFORCE on " + os.path.basename(root) + ", individual seeds")
    fig2.tight_layout()
    png2 = root.rstrip("/\\") + "_per_seed.png"
    fig2.savefig(png2, dpi=130)
    print(png2)
    for v in variants:
        f = [r["final_eval_mean"] for r in data[v]]
        print(f"  {v:>5}: final greedy eval (20 eps) per seed {[round(x, 1) for x in f]}  mean {np.mean(f):.1f}")


if __name__ == "__main__":
    main()
